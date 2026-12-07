# Viva Preparation Guide & 5-Minute Live Demo Script

Every team member should be able to answer all 16 questions below out loud without reading from notes. All numbers cited come directly from our verified NVIDIA Tesla T4 (`sm_75`, CUDA 13.0) runs in `results/` and `profiling/`.

---

## Part 1 — 16 Viva Questions & Crisp Answers

### 1. How does thread-to-pixel mapping work, and why is the grid rounded up?
- Each thread computes one output pixel: `x = blockIdx.x * blockDim.x + threadIdx.x`, `y = blockIdx.y * blockDim.y + threadIdx.y`.
- Grid dimensions use ceiling division: `grid.x = (w + BX - 1) / BX`, `grid.y = (h + BY - 1) / BY`.
- **Why**: If `w` or `h` is not divisible by `BX`/`BY` (e.g., `1001×777` with `16×16` blocks → `63×49` blocks), integer floor division would drop the right/bottom edges. The extra threads in boundary blocks are guarded with `if (x >= w || y >= h) return;` (placed *after* `__syncthreads()` in tiled kernels).

### 2. Why must halo corners be loaded in the tiled kernel?
- A 2D convolution of size $K \times K$ (radius $R = \lfloor K/2 \rfloor$) reads a full square neighborhood `[y-R..y+R] × [x-R..x+R]`, including diagonal offsets `(-R, -R)`, `(+R, -R)`, `(-R, +R)`, `(+R, +R)`.
- For the top-left thread `(0, 0)` of a block, offset `(-R, -R)` falls inside the **top-left corner halo** of the `(BY+2R) × (BX+2R)` shared tile. Missing corner halos would read uninitialized shared memory and corrupt block boundaries.
- Our cooperative strided loop (`for (int idx = tid; idx < tile_w * tile_h; idx += BX * BY)`) covers every index from `0` to `tile_w * tile_h - 1`, guaranteeing all 4 corners are loaded cleanly.

### 3. Why can't out-of-bounds threads return *before* `__syncthreads()` in tiled kernels?
- `__syncthreads()` is a block-wide barrier: **every thread in the block must reach it** (or none of them), otherwise the kernel exhibits undefined behavior / deadlock on boundary blocks of odd-sized images like `1001×777`.
- Furthermore, out-of-bounds threads still help cooperatively load valid clamped halo cells for the in-bounds threads in the same block. Therefore, `if (x >= w || y >= h) return;` is placed strictly *after* `__syncthreads()`.

### 4. Why clamp-to-edge instead of zero-padding?
- Zero-padding injects artificial black (`0`) pixels outside the image border, which darkens image edges during Gaussian blur and triggers false bright edge borders in Sobel.
- Clamp-to-edge (`min(max(coord, 0), dim - 1)`) repeats the nearest boundary pixel so uniform regions touching the border stay uniform (e.g., on `debug_16x16.pgm`, corner `(0,0)` stays `200` after blur and `0` after Sobel).

### 5. Why use `__constant__` memory for Gaussian coefficients, and how much did it help?
- Filter weights are read-only, small (max `7×7 = 49` floats = **196 bytes** in `cmem[3]`), and accessed with **uniform indexing** across all 32 threads in a warp—the ideal broadcast pattern for the constant cache.
- In Experiment 4 (`2048×2048`), isolating `__constant__` (`blur_tiled_global` → `blur_tiled`) delivered **`1.42×` additional blur speedup at `5×5`** (`0.991 → 0.696 ms`) and **`1.43×` at `7×7`** (`1.283 → 0.900 ms`), while also cutting register usage from **49 to 39 registers/thread** (`ptxas_report.txt`).

### 6. Why did tiling lose to naive at `3×3` blur and Sobel `3×3`?
- At `3×3` (`2048×2048`), `blur_naive` (`0.380 ms`) beats `blur_tiled` (`0.421 ms`) and `sobel_naive` (`0.271 ms`) beats `sobel_tiled` (`0.356 ms`).
- On Turing (`sm_75`), the hardware L1/TEX cache already captures the small 9-tap spatial reuse automatically. Explicit shared-memory tiling adds extra address math (`idx / tile_w`, `idx % tile_w`), halo clamping, and a `__syncthreads()` barrier that outweigh the modest 9-tap reuse. At `5×5` (25 taps) and `7×7` (49 taps), reuse scales quadratically and tiling wins decisively (`1.64×` and `1.82×–1.95×`).

### 7. Why did `16×16` beat `8×8` and `32×32` for tiled kernels on Tesla T4?
- In Experiment 2 (`2048×2048`, `k=5`): `16×16` = **`0.836 ms`**, `8×8` = `0.854 ms`, `32×32` = `1.042 ms`.
- **`8×8`** has high halo overhead (`144` loads for `64` outputs = `2.25×` redundant loads) and narrow 8-byte row coalescing.
- **`32×32`** (1,024 threads/block) hits Tesla T4's hardware limit of 1,024 max threads/SM → **only 1 resident block per SM**. Whenever that single block stalls at `__syncthreads()`, the SM has zero other blocks to switch to.
- **`16×16`** runs **4 concurrent blocks/SM** (100% theoretical occupancy, 93.50% achieved in `ncu`) with low halo overhead (`400/256 = 1.56×`).

### 8. Why did we choose dynamic shared memory over a max-size static array?
- With `extern __shared__ unsigned char tile[]` sized to `(BX + 2R) * (BY + 2R)` bytes at launch, `16×16, k=5` uses only **400 B** (vs 1,444 B for worst-case `32×32, k=7`), tightly fitting SM resources across all 9 `(block, ksize)` combinations while keeping `BX, BY` as compile-time template constants.

### 9. What is the end-to-end break-even image size, and why?
- In Experiment 5 (`ksize=5`, `block=16×16`): at `16×16`, CPU (`0.0195 ms`) beats GPU E2E (`0.0692 ms`, `0.28×`) due to fixed PCIe transfer and kernel launch overhead (~`0.07 ms`). By `64×64`, CPU (`0.3086 ms`) is already slower than GPU E2E (`0.0722 ms`, **`4.27×`**). Thus the break-even point is between **`16×16` and `64×64`** (~`32×32` pixels).

### 10. Why did we add `--fmad=false`, and what did `ncu` reveal about its cost?
- `nvcc` defaults to `--fmad=true` (fused multiply-add with a single rounding step), whereas host GCC `-O2` performs separate multiply and add roundings. Over 49-tap (`7×7`) accumulation, 1-ULP differences at `.5` rounding boundaries flipped 2 blur pixels by ±1, which Sobel's ±2 weights amplified to `max_diff=2`.
- Setting `--fmad=false` gave deterministic, bit-exact **`max_diff = 0`** across all 63 benchmark rows. `ncu` directly confirmed the trade-off: `0` fused vs `6,684,672` non-fused FP32 instructions, with an estimated **`+24.8%` speedup** if FMA were re-enabled in a production build where ±1 ULP is acceptable.

### 11. What did Nsight Systems (`nsys`) and Nsight Compute (`ncu`) show? Is `blur_tiled` memory-bound or compute-bound?
- **`nsys` (`2048×2048`, `k=5`)**: `blur_naive` (`1.130 ms`) → `blur_tiled` (`0.505 ms`, **2.24×**), while pageable H2D+D2H transfers consume **~70–77% of end-to-end time** at only `3.21–4.61 GB/s`.
- **`ncu` (`blur_tiled<16,16>`)**: **DRAM throughput is only `10.37%` (`33.14 GB/s`)**, while **SM Compute throughput is `78.31%`** (`IPC = 3.15`) and **L1/TEX is `57.12%`**, with **93.50% achieved occupancy**, **99.65% branch efficiency**, and **0 register spills**.
- **Conclusion**: Naive blur (`0.40 FLOPs/B` uncached) is DRAM-bound, whereas `blur_tiled` raises arithmetic intensity to `25.0 FLOPs/B` (right at Tesla T4's `~25.3 FLOPs/B` FP32 ridge point), shifting the bottleneck off DRAM onto SM compute/L1TEX and PCIe host transfers.

### 12. How did Step 06 extensions directly address the bottlenecks found in Step 05?
1. **Separable 1D Tiled Blur**: Cuts per-pixel taps from $K^2$ to $2K$ (`49 → 14` at `7×7`), reducing `2048×2048, k=7` blur from `0.966 ms` (2D tiled) to **`0.727 ms`** (**1.33×** over 2D tiled, **2.41×** over naive).
2. **Pinned Memory + 3-Stream Batching**: Replaces pageable `cudaMemcpy` with `cudaMallocHost` + `cudaMemcpyAsync` across 3 streams, speeding up 16-image batches by **`5.17×`** at `1024×1024` (`18.25 → 3.53 ms`) and **`4.60×`** at `2048×2048` (`56.82 → 12.35 ms`, `0.772 ms/img`).

### 13. Why did separable 1D blur differ from 2D CPU blur by 1 level on 46/777,777 pixels at `k=5`?
- Floating-point addition/multiplication is not associative: summing 5 horizontal terms into a `float` intermediate and then summing 5 vertical terms rounds differently by 1 ULP from summing 25 terms in one 2D loop, occasionally flipping a pixel sitting right on an `N.5` rounding boundary.
- Verifying GPU separable against `gaussian_blur_separable_cpu` (same two-pass order) confirms exact **`max_diff = 0`**, while `blur_vs_2d` confirms `max_diff <= 1`.

### 14. Why do we discard 1 warm-up run and average ≥ 10 runs without file I/O?
- The first CUDA call initializes the driver/context (`cudaMalloc` took `176–207 ms` in `nsys`), JIT-loads PTX if needed, and warms caches. Discarding 1 warm-up run and excluding disk I/O isolates steady-state compute and transfer latency.

### 15. What did `compute-sanitizer` check, and why test `1001×777` with `k=7, block=32`?
- `memcheck` detects out-of-bounds global/shared memory accesses; `racecheck` detects shared-memory read-after-write or write-after-write hazards (missing `__syncthreads()` or overlapping thread writes).
- `1001×777` with `k=7` (`R=3`) and `block=32×32` is the hardest stress case: non-multiple dimensions in both axes, maximum halo size (`38×38 = 1,444 B`), and multi-iteration strided halo loading. Both tools reported **0 errors and 0 hazards**.

### 16. What optimization would you implement next if you had more time?
- **`uchar4` vectorized global loads/stores**: `ncu` flagged that 1-byte `unsigned char` accesses utilize `8/32 B` per load sector and `16/32 B` per store sector. Loading 4 horizontal pixels per thread via `uchar4` would cut global transactions by 4×.
- **Blur + Sobel kernel fusion** (halo `R + 1`) when only edges are needed, eliminating intermediate `d_blur` global traffic and halving D2H transfer volume.

---

## Part 2 — 5-Minute Live Demo Script

**Minute 0:00 – 0:45 | Clean Build & Hardware Check**
```bash
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
make clean && make
```
*(Point out: 0 warnings under `-Wall -Wextra`, `--fmad=false` for deterministic IEEE-754 parity, `ARCH=sm_75` configurable for any lab GPU.)*

**Minute 0:45 – 1:45 | Run & Verify Odd-Size Image (`1001×777`, `k=7`)**
```bash
python3 tools/gen_images.py
./pipeline --in images/in/natural_1001x777.pgm --ksize 7 --mode tiled --block 16 --verify --out-prefix images/out/demo_tiled
./pipeline --in images/in/natural_1001x777.pgm --ksize 7 --mode stage3 --block 16 --thresh 100 --verify --out-prefix images/out/demo_stage3
```
*(Point out: `Verify [blur]: PASS | max_diff=0`, `Verify [edges]: PASS | max_diff=0`, `Verify [thresh]: PASS | max_diff=0`, and odd dimensions handled cleanly with clamp-to-edge.)*

**Minute 1:45 – 2:45 | Show Speedup & Extension Tables**
```bash
cat results/exp1_image_size.csv
cat results/ext_benchmarks.csv
```
*(Highlight: `437.9×` kernel / `99.0×` E2E speedup at `4096×4096`; `2.41×` separable blur speedup at `k=7`; `4.60×–5.17×` pinned 3-stream batch speedup.)*

**Minute 2:45 – 4:15 | Show Profiling Evidence (`ptxas`, `nsys`, `ncu`, Timeline Chart)**
```bash
head -n 30 profiling/tiled_stats.txt
grep -E "Compute \(SM\)|DRAM Throughput|Achieved Occupancy|Branch Efficiency|Spilling" profiling/ncu_report.txt
```
*(Open `results/plots/exp1_speedup_vs_size.png`, `results/plots/exp4_ablation.png`, `results/plots/exp5_stacked_e2e.png`, and `profiling/screenshots/profile_timeline_breakdown.png`.)*

**Minute 4:15 – 5:00 | Wrap-Up & Questions**
Summarize the optimization arc: CPU (`316 ms` at `2048²`) → Naive (`1.41 ms`) → Tiled+Const (`1.05 ms`, 78.3% SM / 10.4% DRAM) → Separable (`0.73 ms` at `k=7`) + Pinned 3-Stream Batching (`0.77 ms/img` E2E).

---

## Part 3 — Final Submission Packaging Checklist

- [x] Builds from clean (`make clean && make`) with 0 warnings on CUDA 13.0 (`nvcc`) and Windows MSVC (`nmake /NOLOGO cpu-msvc`).
- [x] 3+ test image types (`natural`, `synthetic`, `noisy`) + odd size `1001×777` + `16×16` debug + `64..4096` square scaling verified with `max_diff = 0`.
- [x] `README.md`, `AI_USAGE.md`, `docs/report/REPORT.md`, and `docs/VIVA_PREP.md` complete with 100% real Tesla T4 numbers.
- [x] All `results/*.csv`, `results/setup.txt`, `results/plots/*.png`, `profiling/*.txt`, `profiling/*.nsys-rep`, and `profiling/screenshots/profile_timeline_breakdown.png` present.
- [ ] **Manual final step**: Fill in the 3 team member names and roll numbers on the title page & Section 8 of `docs/report/REPORT.md`, export `docs/report/REPORT.md` to PDF (e.g., via Pandoc, VS Code Markdown PDF, or Google Docs/Typora), and package the submission archive before **19/12/2026**.
