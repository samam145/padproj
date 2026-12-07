# GPU-Accelerated Image Processing Pipeline in CUDA C/C++

**Course:** Parallel and Distributed Computing Lab  
**Project:** Grayscale Image Processing Pipeline (Gaussian Blur → Sobel Edge Detection → Binary Threshold)  
**Group Members:**
- Member A: `[Name — Roll Number]`
- Member B: `[Name — Roll Number]`
- Member C: `[Name — Roll Number]`

**Submission Date:** December 19, 2026  
**Target Hardware:** NVIDIA Tesla T4 (`sm_75`), CUDA 13.0

---

## 1. Introduction

Image filtering and edge detection are foundational operations in computer vision, medical imaging, autonomous navigation, and real-time video analytics. A classic preprocessing pipeline applies a **2D Gaussian blur** to suppress high-frequency sensor noise, followed by a **3×3 Sobel gradient magnitude filter** to extract object boundaries, and an optional **binary threshold** (Stage 3) to produce a crisp binary edge mask.

Because each output pixel depends only on a local neighborhood of input pixels, 2D stencil convolutions expose massive data-level parallelism—over 16.7 million independent pixels for a `4096×4096` image. On a single-threaded CPU, nested convolution loops scale as $O(W \cdot H \cdot K^2)$ and require over 1.4 seconds per `4096×4096` frame at $K=5$. On a CUDA-capable GPU, thousands of threads execute concurrently across Streaming Multiprocessors (SMs), reducing kernel time to a few milliseconds.

However, naive GPU implementations suffer from redundant global memory traffic because neighboring threads repeatedly read overlapping pixels and filter weights. Furthermore, end-to-end acceleration is often bounded by PCIe host-to-device (H2D) and device-to-host (D2H) transfers rather than GPU compute.

In this project, we implement, verify, benchmark, and profile the complete pipeline across **six execution strategies**:
1. **CPU Reference** (`cpu_ref.cpp`): deterministic sequential baseline.
2. **Naive CUDA** (`gpu_naive.cu`): one thread per pixel, all reads from global memory.
3. **Shared-Memory Tiled + Constant-Memory CUDA** (`gpu_tiled.cu`): cooperative halo loading into dynamic shared memory + `__constant__ float c_kernel[49]`.
4. **Ablation Variant — Tiled with Global Kernel** (`blur_tiled_global`): isolates shared-memory pixel reuse from constant-memory coefficient caching.
5. **Stage 3 & Separable 1D Tiled Gaussian** (`gpu_stage3.cu`, `gpu_separable.cu`): adds binary thresholding and reduces Gaussian complexity from $O(K^2)$ to $O(2K)$.
6. **Pinned Memory + Multi-Stream Batching** (`gpu_streams.cu`): uses `cudaMallocHost` and 3 asynchronous CUDA streams to overlap H2D, kernels, and D2H across a 16-image batch.

---

## 2. Design and Implementation

### 2.1 Hand-Implemented PGM I/O & Numerical Specification
All images use 8-bit grayscale binary PGM (`P5`) format implemented from scratch in `src/io_pgm.h` (handling arbitrary `#` comment lines anywhere in the header and consuming the single separator whitespace byte before raw raster bytes). Python helpers (`tools/gen_images.py`, `tools/convert.py`) use Pillow solely for deterministic test-image generation and PNG↔PGM inspection.

To guarantee exact CPU–GPU consistency across every stage:
- **Border Policy**: **Clamp-to-edge** everywhere (`min(max(coord, 0), dim - 1)`), eliminating dark zero-padding frames.
- **Accumulation & Rounding**: All convolutions accumulate in IEEE-754 `float` using the exact same `dy` (outer) / `dx` (inner) loop order, followed by `clamp(round(v), 0, 255)` cast to `unsigned char`.
- **Gaussian Kernel**: Built on host with $\sigma = \{0.8, 1.0, 1.4\}$ for $K \in \{3, 5, 7\}$ and normalized to sum to `1.0f`.
- **Sobel Operator**: Standard 3×3 $G_x, G_y$ masks with $G = \sqrt{G_x^2 + G_y^2}$ clamped to `[0, 255]`.
- **Deterministic Floating-Point (`--fmad=false`)**: By default, `nvcc` fuses multiply-add operations into single-rounding FMA instructions (`--fmad=true`), whereas host GCC `-O2` executes separate multiply and add instructions. Over 49-tap (`7×7`) accumulation, 1-ULP rounding flips at `.5` boundaries caused `max_diff=1` on 2 of 262,144 blur pixels, which Sobel's $\pm 2$ weights amplified to `max_diff=2` on 6 edge pixels. Compiling with `--fmad=false` guarantees bit-exact IEEE-754 parity (`max_diff=0`) across all 2D kernels without weakening verification tolerances.

### 2.2 Thread-to-Pixel Mapping & Grid Rounding-Up
All 2D CUDA kernels launch a 2D grid of `BX × BY` thread blocks (`8×8`, `16×16`, or `32×32`) with rounded-up grid dimensions:
```cpp
dim3 block(BX, BY);
dim3 grid((w + BX - 1) / BX, (h + BY - 1) / BY);
```
Rounding up ensures complete coverage for non-multiple dimensions such as `1001×777` (e.g., `ceil(1001/16) = 63` blocks horizontally, `ceil(777/16) = 49` blocks vertically). Each thread maps to `(x, y) = (blockIdx.x * BX + threadIdx.x, blockIdx.y * BY + threadIdx.y)`.

### 2.3 Shared-Memory Tiling, Halo Diagram & Barrier Safety
In `blur_tiled<BX, BY>` and `sobel_tiled<BX, BY>`, each block computes an interior `BX × BY` output tile requiring a surrounding halo of radius $R = \lfloor K/2 \rfloor$ (`R = 1, 2, 3` for blur; `R = 1` for Sobel), yielding a shared-memory tile of `(BY + 2R) × (BX + 2R)`:

```text
          |<---- R ---->|<------ BX ------>|<---- R ---->|
        --+-------------+------------------+-------------+--
          | Top-Left    |     Top Halo     | Top-Right   |  ^
          | Corner Halo |   (R x BX)       | Corner Halo |  R
        --+-------------+------------------+-------------+--
          |             |                  |             |  ^
          | Left Halo   |  Output Tile     | Right Halo  |  BY
          | (BY x R)    |   (BX x BY)      | (BY x R)    |  v
        --+-------------+------------------+-------------+--
          | Bottom-Left |   Bottom Halo    | Bottom-Right|  ^
          | Corner Halo |   (R x BX)       | Corner Halo |  R
        --+-------------+------------------+-------------+--
          |<------------ tile_w = BX + 2*R ------------->|
```

**Cooperative Strided Halo Loading**: Every thread in the block computes its linear ID `tid = threadIdx.y * BX + threadIdx.x` and loops `for (int idx = tid; idx < tile_w * tile_h; idx += BX * BY)`, mapping `idx` to `(tx, ty)`, clamping global coordinates `(tile_x0 + tx, tile_y0 + ty)` to `[0, w-1] × [0, h-1]`, and writing `tile[idx]`. This guarantees:
1. **All 4 corner halos** are loaded cleanly with zero missed cells.
2. **Zero write-write races** (each `idx` is owned by exactly one thread).
3. **Zero barrier divergence**: **no thread returns before `__syncthreads()`**. Out-of-bounds threads (`x >= w || y >= h`) still participate in cooperative loading and reach `__syncthreads()`, returning only *after* the barrier before the compute/write phase.

**Dynamic Shared Memory Sizing**: We use templated `<int BX, int BY>` with `extern __shared__ unsigned char tile[]` sized tightly to `(BX + 2R) * (BY + 2R)` bytes per launch instead of allocating a worst-case static buffer:

| Block (`BX × BY`) | `R=1` (3×3 / Sobel) | `R=2` (5×5) | `R=3` (7×7) |
|---|---:|---:|---:|
| `8×8` | 100 B | 144 B | 196 B |
| `16×16` | 324 B | 400 B | 484 B |
| `32×32` | 1,156 B | 1,296 B | 1,444 B |

### 2.4 Memory Hierarchy & Constant Memory
- **Global Memory**: Stores input/output images (`unsigned char`, 1 B/pixel). In `blur_naive` and `blur_tiled_global`, Gaussian weights also reside in global memory.
- **Shared Memory**: On-chip scratchpad caching `(BY+2R)×(BX+2R)` pixels per block, eliminating redundant global pixel fetches across the $K^2$ stencil.
- **Constant Memory**: `__constant__ float c_kernel[49]` (196 bytes in `cmem[3]`), uploaded once per `ksize` via `cudaMemcpyToSymbol`. Because all 32 threads in a warp read the same `c_kernel[krow + dx + R]` address simultaneously, the constant cache broadcasts the value in a single cycle.
- **Registers**: Thread-local accumulators (`acc`, `gx`, `gy`) and hard-coded 3×3 Sobel weights reside in registers with **0 bytes of register spilling**.

### 2.5 Stage 3 & Bonus Extensions (Step 06)
1. **Stage 3 Binary Threshold (`gpu_stage3.cu`)**: Pointwise `threshold_gpu` (`out[i] = (in[i] >= thresh) ? 255 : 0`) completing the 3-stage pipeline (`--mode stage3 --thresh 100`).
2. **Separable 1D Tiled Gaussian (`gpu_separable.cu`)**: Factors $G_{2D}(dx, dy) = g_{1D}(dx) \cdot g_{1D}(dy)$ into `blur_sep_horiz` (tile `BY × (BX+2R)` `unsigned char` → `float` intermediate) and `blur_sep_vert` (tile `(BY+2R) × BX` `float` → `unsigned char`), using `__constant__ float c_kernel_1d[7]` and reducing filter taps from $K^2$ to $2K$ (25→10 at $K=5$, 49→14 at $K=7$).
3. **Pinned Memory + Multi-Stream Batching (`gpu_streams.cu`)**: Allocates page-locked host buffers via `cudaMallocHost` and dispatches 16 images round-robin across 3 CUDA streams using `cudaMemcpyAsync`, overlapping H2D, tiled kernels, and D2H on the PCIe bus and SM engines.

---

## 3. Experimental Setup

All benchmarks and profiling runs were executed on Google Colab's NVIDIA Tesla T4 GPU (`results/setup.txt`, `profiling/occupancy_report.txt`):

| Parameter | Recorded Value |
|---|---|
| **GPU Model** | NVIDIA Tesla T4 (Turing, Compute Capability 7.5) |
| **Multiprocessors (SMs)** | 40 SMs (1,024 max threads/SM, warp size 32) |
| **Global Memory / Peak DRAM BW** | 14,912 MB GDDR6, 5,001 MHz, 256-bit bus → **320.06 GB/s** |
| **Shared Memory** | 65,536 B / SM, 49,152 B / block |
| **CUDA Driver / Runtime** | CUDA 13.0 / 13.0 |
| **Compiler Flags** | `nvcc -O2 -std=c++17 -arch=sm_75 --fmad=false -Xcompiler -Wall,-Wextra` |
| **Test Images** | `natural`, `synthetic`, `noisy` (`512²`, `1001×777`), `debug_16x16`, and square scaling `64²..4096²` |
| **Timing Methodology** | 1 warm-up run discarded + **10 timed runs** (mean & sample std dev); `std::chrono` for CPU, `cudaEvent_t` for GPU (kernel-only, H2D, D2H, and end-to-end); **no file I/O inside timed regions** |

---

## 4. Results

### 4.1 Correctness & Memory Safety
- **Bit-Exact Verification**: Every single one of the **63 core benchmark rows** (`results/benchmarks.csv`) and **29 extension rows** (`results/ext_benchmarks.csv`) passed CPU verification with **`max_diff = 0`** (`0` mismatches, `0` errors).
- **Separable vs 2D IEEE-754 Check**: Separable GPU matched `gaussian_blur_separable_cpu` with `max_diff = 0` on both blur and edges, and matched 2D `gaussian_blur_cpu` within `max_diff <= 1` (`46 / 777,777` pixels at `k=5`, `19 / 777,777` at `k=7` due to 1-ULP re-association at `.5` rounding boundaries).
- **Sanitizer Verification**: `compute-sanitizer --tool memcheck` and `--tool racecheck` reported **0 errors and 0 hazards** across naive, tiled, stage3, separable, and streams modes on odd-sized `1001×777` images with `ksize=7` and `block=32×32`.

### 4.2 Experiment 1 — Image Size Scaling (`ksize=5`, `block=16×16`)

| Size | CPU (ms) | Naive Kern (ms) | Tiled Kern (ms) | Naive E2E (ms) | Tiled E2E (ms) | Tiled Kern Speedup | Tiled E2E Speedup | `max_diff` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `512×512` | 22.767 | 0.103 | 0.084 | 0.407 | 0.380 | **271.3×** | **59.9×** | 0 |
| `1024×1024` | 79.767 | 0.366 | 0.272 | 1.355 | 1.240 | **292.8×** | **64.3×** | 0 |
| `2048×2048` | 316.377 | 1.409 | 1.052 | 4.442 | 4.131 | **300.8×** | **76.6×** | 0 |
| `4096×4096` | 1447.029 | 5.586 | 3.305 | 17.161 | 14.617 | **437.9×** | **99.0×** | 0 |

![Experiment 1: Execution Time vs Image Size](../../results/plots/exp1_time_vs_size.png)
![Experiment 1: Speedup vs Image Size](../../results/plots/exp1_speedup_vs_size.png)

*Analysis*: CPU time grows linearly with pixel count ($4\times$ per doubling of width/height), reaching `1.447 s` at `4096×4096`. GPU kernel speedup scales from `271.3×` to `437.9×` as larger grids amortize launch overhead and saturate all 40 SMs. End-to-end speedup reaches `99.0×` at `4096×4096`, bounded below kernel speedup by PCIe transfers.

### 4.3 Experiment 2 — Thread Block Size Sweep (`2048×2048`, `ksize=5`)

| Block | Naive Blur (ms) | Naive Sobel (ms) | Naive Total (ms) | Tiled Blur (ms) | Tiled Sobel (ms) | Tiled Total (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `8×8` | 1.330 | 0.388 | 1.718 | 0.570 | 0.284 | 0.854 |
| **`16×16`** | 0.877 | 0.216 | 1.092 | **0.546** | 0.290 | **0.836** |
| `32×32` | 0.808 | 0.272 | 1.079 | 0.644 | 0.398 | 1.042 |

![Experiment 2: Kernel Time by Block Size](../../results/plots/exp2_block_size.png)

*Analysis*: **`16×16` is the optimal block size for tiled execution (`0.836 ms`)**. At `8×8`, each tile has a high halo-to-interior ratio (`12×12 = 144` loads for only `64` outputs, `2.25×` overhead) and 8-pixel rows reduce coalescing efficiency. At `32×32` (1,024 threads/block), Turing's limit of 1,024 threads/SM allows only **1 resident block per SM** (`occupancy_report.txt`), so when that single block waits at `__syncthreads()`, the SM has no other block to schedule—degrading tiled time from `0.836 ms` to `1.042 ms`. `16×16` keeps **4 concurrent blocks/SM** (100% theoretical occupancy) with low halo overhead (`400/256 = 1.56×`).

### 4.4 Experiment 3 — Filter Size Scaling (`2048×2048`, `block=16×16`)

| Filter | CPU (ms) | Naive Blur (ms) | Tiled Blur (ms) | Blur Speedup (Tiled/Naive) | Naive Total (ms) | Tiled Total (ms) | Total Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| `3×3` | 326.559 | 0.380 | 0.421 | **0.90×** | 0.649 | 0.776 | **0.84×** |
| `5×5` | 316.377 | 1.140 | 0.695 | **1.64×** | 1.411 | 1.051 | **1.34×** |
| `7×7` | 467.505 | 1.755 | 0.966 | **1.82×** | 2.026 | 1.323 | **1.53×** |

![Experiment 3: Kernel Time by Filter Size](../../results/plots/exp3_filter_size.png)

*Analysis*: At `3×3`, naive blur (`0.380 ms`) beats tiled blur (`0.421 ms`) because Turing's hardware L1/TEX cache already captures 9-tap spatial locality without paying for shared-memory address calculation, halo clamping loops, and `__syncthreads()`. As the stencil widens to `5×5` (25 taps) and `7×7` (49 taps), arithmetic reuse per loaded pixel grows quadratically, pushing tiled blur speedup to **1.64×** (`5×5`) and **1.82×** (`7×7`).

### 4.5 Experiment 4 — Naive vs Tiled Ablation (Shared Memory vs Constant Memory)

| Config (`block=16×16`) | Naive Blur (ms) | Tiled + Global Kernel (ms) | Tiled + `__constant__` (ms) | Gain from Tiling Only | Additional Gain from `__constant__` | Combined Blur Gain |
|---|---:|---:|---:|---:|---:|---:|
| `2048×2048`, `k=3` | 0.379 | 0.443 | 0.420 | 0.86× | 1.05× | 0.90× |
| `2048×2048`, `k=5` | 1.139 | 0.991 | 0.696 | **1.15×** | **1.42×** | **1.64×** |
| `2048×2048`, `k=7` | 1.753 | 1.283 | 0.900 | **1.37×** | **1.43×** | **1.95×** |
| `128×128`, `k=3` (small) | 0.0080 | 0.0088 | 0.0085 | 0.91× | 1.04× | 0.94× |

![Experiment 4: Shared Memory vs Constant Memory Ablation](../../results/plots/exp4_ablation.png)

*Analysis*: Separating shared-memory tiling (`blur_tiled_global`) from `__constant__` memory (`blur_tiled`) reveals that **both optimizations contribute substantially** at `5×5` and `7×7`. At `7×7`, shared-memory pixel reuse yields `1.37×` (`1.753 → 1.283 ms`), while moving the 49 float weights to `__constant__` adds another `1.43×` (`1.283 → 0.900 ms`) and cuts register pressure from **49 to 39 registers/thread** (`ptxas_report.txt`). Conversely, **two low-gain cases** prove tiling is not universally faster: (1) **Sobel `3×3`** (`0.271 ms` naive vs `0.356 ms` tiled) where hard-coded register weights + L1 cache already capture 3×3 reuse, and (2) **small `128×128, k=3` images** (`0.0152 ms` naive vs `0.0164 ms` tiled total) where launch latency dominates.

### 4.6 Experiment 5 — Kernel vs End-to-End & Break-Even Size (`ksize=5`, `block=16×16`, Tiled)

| Size | CPU (ms) | Kernel (ms) | H2D (ms) | D2H (ms) | E2E (ms) | Transfer Share | E2E Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `16×16` | 0.0195 | 0.0175 | 0.0109 | 0.0275 | 0.0692 | 55.5% | **0.28×** (CPU wins) |
| **`64×64`** | 0.3086 | 0.0172 | 0.0117 | 0.0282 | 0.0722 | 55.3% | **4.27× (Break-even passed)** |
| `128×128` | 1.1370 | 0.0182 | 0.0183 | 0.0334 | 0.0828 | 62.4% | 13.73× |
| `256×256` | 5.1569 | 0.0284 | 0.0394 | 0.0623 | 0.1435 | 70.9% | 35.94× |
| `512×512` | 22.7673 | 0.0797 | 0.0836 | 0.1786 | 0.3547 | 73.9% | 64.18× |
| `1024×1024` | 79.7670 | 0.2564 | 0.2994 | 0.6366 | 1.2054 | 77.7% | 66.18× |
| `2048×2048` | 316.3771 | 0.9846 | 0.9493 | 2.0540 | 4.0018 | 75.0% | 79.06× |
| `4096×4096` | 1447.0294 | 3.1160 | 3.6832 | 7.6015 | 14.4141 | 78.3% | **100.39×** |

![Experiment 5: End-to-End Transfer vs Kernel Breakdown](../../results/plots/exp5_stacked_e2e.png)

*Analysis*: The **end-to-end break-even image size lies between `16×16` (`0.28×`) and `64×64` (`4.27×`)** (~32×32 pixels). For all practical resolutions (`512²–4096²`), PCIe H2D + D2H transfers consume **73.9%–78.3%** of end-to-end runtime at only `3.21–4.61 GB/s` (pageable host memory), making transfer optimization the highest-leverage next step.

### 4.7 Step 06 Extensions — Separable Blur, Stage 3, and Pinned Multi-Stream Batching

**Separable 1D Tiled Blur (`results/ext_benchmarks.csv`, `2048×2048`, `block=16×16`):**

| Filter | 2D Naive Blur (ms) | 2D Tiled Blur (ms) | 1D Separable Blur (ms) | Sep vs Naive | Sep vs 2D Tiled |
|---|---:|---:|---:|---:|---:|
| `3×3` | 0.346 | 0.391 | 0.588 | 0.59× | 0.66× |
| `5×5` | 1.143 | 0.695 | **0.671** | **1.70×** | **1.04×** |
| `7×7` | 1.756 | 0.966 | **0.727** | **2.41×** | **1.33×** |

At `4096×4096, k=5`, separable blur achieves **`2.448 ms`** vs `2.750 ms` (2D tiled, `1.12×`) and `4.521 ms` (naive, `1.85×`). At `3×3`, the extra pass and `float` intermediate write outweigh 9→6 tap savings, confirming $O(2K)$ separability pays off for $K \ge 5$.

**Stage 3 Binary Threshold (`k=5`, `thresh=100`):** Adds only **`0.138 ms`** at `2048×2048` and **`0.550 ms`** at `4096×4096` (`max_diff = 0`).

**Pinned Memory + 3-Stream Batching (`16 images`, `k=5`, `block=16×16`):**

| Image Size | Pageable 1-Stream (ms) | Pinned 1-Stream (ms) | Pinned 3-Streams (ms) | ms / Image (3-Streams) | Speedup vs Pageable | Speedup vs Pinned-1s |
|---|---:|---:|---:|---:|---:|---:|
| `1024×1024` | 18.249 | 7.050 | **3.530** | **0.221 ms/img** | **5.17×** | **2.00×** |
| `2048×2048` | 56.815 | 23.595 | **12.351** | **0.772 ms/img** | **4.60×** | **1.91×** |

![Extension 1: Separable vs 2D Gaussian Blur](../../results/plots/ext1_separable_vs_2d.png)
![Extension 2: Pinned Memory + 3-Stream Batching](../../results/plots/ext2_streams_batch.png)

---

## 5. Profiling Analysis

### 5.1 Compiler Resource Usage (`ptxas`) & Theoretical Occupancy
From `profiling/ptxas_report.txt` and `profiling/occupancy_report.txt`:

| Kernel | Registers / Thread | Barriers | Spill Loads / Stores | `cmem[3]` (B) | Theoretical Occupancy (`8×8`/`16×16`/`32×32`) |
|---|---:|---:|---:|---:|---:|
| `blur_naive` | 33 | 0 | 0 / 0 | 0 | 100.0% / 100.0% / 100.0% |
| `sobel_naive` | 24 | 0 | 0 / 0 | 0 | 100.0% / 100.0% / 100.0% |
| `blur_tiled_global` | 49 | 1 | 0 / 0 | 0 | 100.0% / 100.0% / 100.0% |
| `blur_tiled` | **39** | 1 | **0 / 0** | **196** | **100.0% / 100.0% / 100.0%** |
| `sobel_tiled` | **23** | 1 | **0 / 0** | 0 | **100.0% / 100.0% / 100.0%** |

Every kernel compiles with **zero register spilling** and achieves **100% theoretical occupancy** (32 warps/SM on Tesla T4). Moving coefficients into `__constant__` reduced `blur_tiled` register pressure by 10 registers/thread (49 → 39).

### 5.2 Nsight Systems (`nsys`) Timeline & Transfer Bottleneck
From `profiling/naive_stats.txt`, `profiling/tiled_stats.txt`, and `profiling/streams_stats.txt` (`2048×2048`, `k=5`, `block=16×16`):
- **Kernel speedup**: `blur_naive` averages **`1.130 ms`** vs `blur_tiled` **`0.505 ms`** (**2.24×** speedup in `nsys`); `sobel_naive` (`0.283 ms`) and `sobel_tiled` (`0.280 ms`) are virtually tied.
- **Transfer dominance**: On the GPU memcpy timeline, D2H (`2×` image size for blur + edges) takes `64.3%–64.7%` of transfer time (`~0.652–0.690 ms/call`) and H2D takes `35.3%–35.7%` (`~0.664 ms/call` for tiled). Combined pageable transfers dominate end-to-end runtime (`~70–77%`). Note that one-time CUDA context initialization inside the first `cudaMalloc` (`176–207 ms`) occurs strictly outside timed regions.
- **Multi-stream overlap confirmed (`profiling/streams_stats.txt`)**: NVTX ranges show 16-image batch wall time dropping from **`63.01 ms`** (`Batch_Pageable_1Stream`) → **`28.00 ms`** (`Batch_Pinned_1Stream`, **2.25×** from DMA pinned memory) → **`13.93 ms`** (`Batch_Pinned_MultiStream`, **4.52×** total, **2.01×** additional from 3-stream H2D/kernel/D2H overlap).

![Profiling Timeline & Effective Bandwidth Breakdown](../../profiling/screenshots/profile_timeline_breakdown.png)

### 5.3 Nsight Compute (`ncu --set full`) Hardware Counters & Roofline Analysis
Hardware counters collected on `blur_tiled<16,16>` (`2048×2048`, `ksize=5`, `profiling/ncu_report.txt`):

| Nsight Compute Metric | Measured Value | Interpretation |
|---|---:|---|
| **Compute (SM) Throughput** | **78.31%** | Primary on-chip limiter (`Executed IPC = 3.15`) |
| **L1/TEX Cache Throughput** | **57.12%** | Shared memory + L1 load/store pipes active |
| **DRAM Throughput** | **10.37%** (`33.14 GB/s`) | **No longer DRAM-bound** (only ~10% of `320.06 GB/s` peak) |
| **L2 Cache Hit Rate** | **76.65%** | Strong L2 spatial reuse across neighboring tiles |
| **Achieved Occupancy** | **93.50%** (`29.92 / 32` warps/SM) | Near-ideal latency hiding (theoretical 100%) |
| **Branch Efficiency** | **99.65%** | Almost zero warp divergence |
| **Local Memory Spilling** | **0 requests (0%)** | Clean register allocation (39 regs/thread) |
| **FP32 Fused / Non-Fused Ops** | **0 / 6,684,672** | Direct effect of `--fmad=false` (`ncu` est. `+24.8%` with FMA) |
| **Global Sector Utilization** | `8.0/32 B` load, `16.0/32 B` store | 1-byte `unsigned char` per thread; `uchar4` vectorization opportunity |

**Roofline & Arithmetic Intensity (`profiling/bandwidth_roofline_summary.txt`)**:
A 5×5 Gaussian blur executes **50 FLOPs/pixel** (`25 mul + 25 add`). With naive uncached global reads (`25 B` pixels + `100 B` float weights + `1 B` write = `126 B/pixel`), arithmetic intensity is only **0.40 FLOPs/byte**—deeply memory-bound relative to the Tesla T4 FP32 ridge point (~`8.1 TFLOP/s / 320 GB/s = 25.3 FLOPs/byte`). Shared-memory tiling + constant memory reduces ideal DRAM traffic to `2 B/pixel` (1 B read + 1 B write), raising arithmetic intensity to **25.0 FLOPs/byte** (and **49.0 FLOPs/byte** at `7×7`)—right at/above the ridge point! `ncu` directly confirms this regime shift: DRAM utilization drops to `10.37%` while SM compute rises to `78.31%`.

---

## 6. Discussion and Conclusion

This project demonstrated the full GPU optimization cycle—from correctness-first CPU baselines to profiler-driven CUDA optimization:
1. **Correctness & Determinism**: Enforcing one clamp-to-edge policy, identical loop order, and `--fmad=false` achieved bit-exact `max_diff=0` parity across every 2D kernel and sanitizer-clean execution on odd `1001×777` dimensions. `ncu` quantified the exact cost of disabling FMA (`+24.8%` estimated speedup if `--fmad=true` is enabled in production where $\pm 1$ ULP is acceptable).
2. **Memory-Hierarchy Trade-offs**: Shared-memory tiling + `__constant__` memory delivered `1.64×–1.95×` blur speedups at `5×5` and `7×7` and `437.9×` kernel speedup over CPU at `4096×4096`, while our ablation proved why small `3×3` stencils (Sobel, `3×3` blur) are already well-served by Turing's hardware L1 cache.
3. **Closing the Bottlenecks Identified by Profiling**: `nsys` and `ncu` proved that once `blur_tiled` eliminated the DRAM bottleneck (`10.37%` DRAM vs `78.31%` SM), two bottlenecks remained: $O(K^2)$ compute at large filter radii and PCIe pageable transfers (`70–78%` of E2E). Step 06 directly closed both—**separable 1D blur** achieved `2.41×` over naive (`1.33×` over 2D tiled) at `7×7`, and **pinned memory + 3-stream batching** achieved **`4.60×–5.17×`** batch throughput speedup over pageable sequential execution.
4. **Future Work**: `ncu` highlighted 1-byte global access granularity (`8/32 B` load, `16/32 B` store sector utilization). Vectorizing global loads/stores with `uchar4` (processing 4 pixels per thread) and fusing Blur + Sobel into a single kernel (`halo = R + 1`, avoiding intermediate blur D2H when only edges are needed) are clear next steps.

---

## 7. Acknowledgments

We acknowledge the use of **Google Antigravity (Gemini)** as an AI coding, debugging, and documentation assistant for boilerplate generation, build/compatibility fixes (Linux GCC `<cmath>` overloads, `--fmad=false`, NVTX3 headers), and Markdown report formatting. All experiments, sanitizer checks, Nsight Systems (`nsys`), and Nsight Compute (`ncu`) runs were executed and verified directly on Google Colab (Tesla T4), and every team member has reviewed and understands all source code and profiling evidence. Full details are recorded in `AI_USAGE.md`.

---

## 8. Contribution Statement

| Team Member | Primary Responsibilities | Review & Viva Readiness |
|---|---|---|
| **Member A** (`[Name — Roll No]`) | Step 01–02: Hand-written PGM I/O (`io_pgm.h`), CPU reference (`cpu_ref.cpp`), verification (`verify.h`), naive CUDA kernels (`gpu_naive.cu`), test image generation (`gen_images.py`). | Reviewed all tiled, profiling, and extension code; prepared to explain all stages. |
| **Member B** (`[Name — Roll No]`) | Step 03 & 06: Shared-memory tiled + `__constant__` kernels (`gpu_tiled.cu`), ablation kernel (`blur_tiled_global`), Stage 3 threshold (`gpu_stage3.cu`), separable 1D blur (`gpu_separable.cu`), pinned multi-stream batching (`gpu_streams.cu`). | Reviewed CPU reference, benchmarks, and Nsight analysis; prepared to explain all stages. |
| **Member C** (`[Name — Roll No]`) | Step 04, 05 & 07: `--mode bench` & `--mode profile` harnesses, NVTX3 instrumentation (`nvtx_utils.h`), plotting & roofline scripts (`plot.py`, `plot_ext.py`, `analyze_profile.py`), Nsight Systems/Compute profiling, technical report & demo script. | Reviewed all CUDA kernels and correctness checks; prepared to explain all stages. |
