# GPU-Accelerated Image Processing Pipeline (CUDA C/C++)

Parallel and Distributed Computing Lab — Grayscale Image Processing Pipeline:
**8-bit PGM Input → Gaussian Blur (3×3 / 5×5 / 7×7) → 3×3 Sobel Edge Detection → Binary Threshold (Stage 3)**, implemented and verified across **CPU**, **Naive CUDA**, **Shared-Memory Tiled + Constant-Memory CUDA**, **Separable 1D Tiled CUDA**, and **Pinned-Memory Multi-Stream Batching**.

---

## Key Verified Results (NVIDIA Tesla T4, CUDA 13.0, `sm_75`, `--fmad=false`)

- **Correctness**: All 63 core benchmark runs and all Step 06 extension runs verified against CPU reference with **`max_diff = 0`** (separable 1D blur vs 2D CPU `max_diff <= 1`). `compute-sanitizer` (`memcheck` and `racecheck`) reported **0 errors and 0 hazards** on odd-sized `1001×777` images at `ksize=7`, `block=32×32`.
- **Peak Speedup (`4096×4096`, `ksize=5`, `block=16×16`)**: **437.9×** kernel speedup (`1447.03 ms` CPU → `3.305 ms` tiled GPU) and **99.0×** end-to-end speedup (`14.617 ms` including H2D + D2H).
- **Profiling (`ncu --set full` on `blur_tiled<16,16>`, `2048×2048`, `ksize=5`)**: **0 register spills** (39 regs/thread), **100% theoretical / 93.50% achieved occupancy**, **99.65% branch efficiency**, **78.31% SM throughput** vs **10.37% DRAM throughput** (`33.14 GB/s`).
- **Step 06 Extensions**:
  - **Separable 1D Blur (`2048×2048`, `ksize=7`)**: `0.727 ms` vs `0.966 ms` 2D tiled (**1.33×** faster) and `1.756 ms` naive (**2.41×** faster).
  - **Pinned Memory + 3-Stream Batching (16 images, `ksize=5`)**: **5.17×** speedup at `1024×1024` (`18.249 ms` → `3.530 ms`, `0.221 ms/img`) and **4.60×** speedup at `2048×2048` (`56.815 ms` → `12.351 ms`, `0.772 ms/img`).

---

## Requirements

- **GPU / CUDA (Linux / Colab / Lab)**: NVIDIA GPU (compute capability `sm_75` default; override via `ARCH=sm_XX`), CUDA Toolkit (`nvcc`), GNU `make`, `compute-sanitizer`, Nsight Systems (`nsys`), optional Nsight Compute (`ncu`).
- **Windows CPU-Only Build**: Visual Studio 2022 Build Tools (`cl.exe`, `nmake.exe` via `vcvars64.bat`).
- **Python 3.10+**: `pillow`, `numpy`, `matplotlib` (headless `Agg` backend for plots and image tools).

---

## Build Instructions

### Linux / Google Colab / Lab GPU
```bash
# Default target sm_75 (Tesla T4)
make clean && make

# Custom GPU architecture (e.g., Ampere RTX 30xx = sm_86, Ada = sm_89)
make clean && make ARCH=sm_86

# Build with ptxas register and shared/constant memory report
make ptxas
```

### Windows (CPU-Only Fallback, Zero Warnings `/W4 /WX`)
From an **x64 Native Tools Command Prompt for VS 2022** (or after running `vcvars64.bat`):
```powershell
nmake /NOLOGO cpu-msvc
```

---

## Quick Run Examples

```bash
# 1. Generate all deterministic P5 PGM test images in images/in/
python3 tools/gen_images.py

# 2. CPU reference on 16x16 debug image with matrix printout for border inspection
./pipeline --in images/in/debug_16x16.pgm --ksize 5 --mode cpu --out-prefix images/out/debug --debug

# 3. Naive CUDA + CPU verification on odd-size 1001x777 image
./pipeline --in images/in/natural_1001x777.pgm --ksize 7 --mode naive --block 16 --verify --out-prefix images/out/naive_odd

# 4. Shared-memory tiled + constant-memory CUDA + verification
./pipeline --in images/in/natural_2048.pgm --ksize 5 --mode tiled --block 16 --verify --out-prefix images/out/tiled_2048

# 5. Stage 3 full pipeline (Blur -> Sobel -> Binary Threshold)
./pipeline --in images/in/synthetic_1001x777.pgm --ksize 5 --mode stage3 --block 16 --thresh 100 --verify --out-prefix images/out/stage3

# 6. Bonus: Separable 1D tiled Gaussian blur + tiled Sobel
./pipeline --in images/in/natural_2048.pgm --ksize 7 --mode separable --block 16 --verify --out-prefix images/out/sep_2048

# 7. Bonus: Pinned memory + 3-stream batch processing (16 images)
./pipeline --in images/in/natural_2048.pgm --ksize 5 --mode streams --block 16 --batch 16 --streams 3 --verify --out-prefix images/out/streams_2048

# 8. Convert PGM outputs to PNG for visual inspection
python3 tools/convert.py to-png images/out/tiled_2048_edges.pgm images/out/tiled_2048_edges.png
```

---

## Reproducing All Experiments, Plots & Profiling

```bash
# Generate test images (16, 64, 128, 256, 512, 1024, 2048, 4096, and 1001x777)
python3 tools/gen_images.py

# Core 5 experiments -> results/setup.txt, results/benchmarks.csv, results/exp1..5.csv + 6 plots
make bench && python3 tools/plot.py

# Step 05 profiling -> profiling/ptxas_report.txt, occupancy_report.txt, nsys/ncu reports, timeline chart
make profile

# Step 06 extension benchmarks -> results/ext_benchmarks.csv + 2 extension plots
make bench_ext && python3 tools/plot_ext.py
```

---

## Repository Structure

```text
PADPROJ/
├── Makefile                    # nvcc build (ARCH, --fmad=false, -ldl), bench, bench_ext, ptxas, profile, cpu-msvc
├── README.md                   # Project overview, build/run instructions, and reproduction guide
├── AI_USAGE.md                 # Transparent AI-assistance disclosure
├── AGENTS.md                   # Project-wide coding, numerical, timing, and verification rules
├── src/
│   ├── main.cu                 # CLI driver, benchmark suites (--mode bench / bench_ext / profile)
│   ├── io_pgm.h                # Hand-implemented 8-bit binary PGM (P5) reader/writer (comment-safe)
│   ├── cpu_ref.h / .cpp        # CPU reference: 2D & separable Gaussian blur, Sobel, binary threshold
│   ├── gpu_naive.h / .cu       # Naive global-memory CUDA kernels + occupancy query
│   ├── gpu_tiled.h / .cu       # Shared-memory tiled + __constant__ memory CUDA kernels + ablation variant
│   ├── gpu_stage3.h / .cu      # Stage 3 binary threshold kernel & 3-stage pipeline
│   ├── gpu_separable.h / .cu   # Separable 1D tiled Gaussian blur (horizontal + vertical passes)
│   ├── gpu_streams.h / .cu     # Pinned host memory (cudaMallocHost) + multi-stream batch pipeline
│   ├── cuda_utils.h            # CUDA_CHECK / CUDA_CHECK_LAST error-checking macros
│   ├── nvtx_utils.h            # Header-only NVTX3 RAII range helpers
│   ├── timing.h                # CpuTimer (chrono), GpuEventTimer (cudaEvent_t), mean/stddev helper
│   └── verify.h                # CPU vs GPU max_diff / mismatch / error comparator
├── tools/
│   ├── gen_images.py           # Deterministic PGM test image generator (natural, synthetic, noisy, odd, sizes)
│   ├── convert.py              # Pillow PNG <-> PGM conversion and resizing utility
│   ├── plot.py                 # Generates 6 core experiment plots into results/plots/
│   ├── plot_ext.py             # Generates 2 Step 06 extension plots into results/plots/
│   ├── profile_colab.sh        # Automated ptxas + occupancy + nsys + ncu + analysis profiling runner
│   └── analyze_profile.py      # Analytical effective bandwidth, arithmetic intensity & timeline plotter
├── results/
│   ├── setup.txt               # Recorded GPU model, CUDA version, and nvcc flags
│   ├── benchmarks.csv          # All 63 core benchmark rows (also split into exp1..5 CSVs)
│   ├── ext_benchmarks.csv      # All 29 Step 06 extension benchmark rows
│   └── plots/                  # 8 generated PNG charts (exp1..5 + ext1..2)
├── profiling/
│   ├── ptxas_report.txt        # Register, spill, shared/constant memory compiler stats
│   ├── occupancy_report.txt    # Runtime theoretical occupancy and peak DRAM bandwidth
│   ├── naive_stats.txt         # Nsight Systems exported kernel/memcpy/API/NVTX tables (naive)
│   ├── tiled_stats.txt         # Nsight Systems exported kernel/memcpy/API/NVTX tables (tiled)
│   ├── streams_stats.txt       # Nsight Systems exported tables (16-image multi-stream batch)
│   ├── ncu_report.txt          # Nsight Compute full hardware-counter report on blur_tiled<16,16>
│   ├── bandwidth_roofline_summary.txt
│   └── screenshots/            # Visual timeline/bandwidth breakdown chart
└── docs/
    ├── report/REPORT.md        # Complete technical report (ready for PDF export)
    └── VIVA_PREP.md            # 15+ viva Q&A cards + 5-minute live demo script
```
