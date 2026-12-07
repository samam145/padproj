# GPU Image Processing Pipeline — Roadmap (for Antigravity)

Course: Parallel and Distributed Computing Lab · 20 marks · group of 3 · **deadline 19/12/2026 (no extension)**
Goal: grayscale image -> Gaussian blur (3/5/7) -> Sobel edge map. Each stage in 3 versions: CPU, naive CUDA, optimized CUDA (shared-memory tiling + constant memory).

## How to use these files
1. Open an empty folder in Antigravity, drop this ROADMAP.md in it and copy the "Global rules" block below into `AGENTS.md` (or your Rules panel) so every agent session follows it.
2. Run the step files in order (`01` -> `07`). Start a new agent task per step, attach ROADMAP.md + that step file.
3. Do not move to the next step until that step's "Done when" checklist passes.
4. After each step, **read the code and be able to explain it** (viva marks are individual, and the handout bans unacknowledged AI code). Keep a running `AI_USAGE.md` (see step 07).

## Before anything: check your GPU
Run `nvidia-smi` and `nvcc --version`. CUDA needs an NVIDIA GPU. If your machine has none, write code anywhere but build/run/benchmark/profile on the lab machines (they are the grading target). Ask the agent to keep the Makefile compatible with the lab (`-arch` flag via variable, default `sm_75`; change to match the lab GPU).

## Global rules (paste into AGENTS.md)
- Language: C/C++ with CUDA. Build with Makefile (`make`, `make clean`, `make bench`). No external libs except optional `stb_image.h`.
- Images: 8-bit grayscale PGM (P5) read/write implemented by hand. Provide `tools/convert.py` (Pillow) for PNG<->PGM, resizing, test-image generation.
- **One border policy everywhere: clamp-to-edge** (CPU, naive, tiled, all stages).
- Accumulate in `float`; output = clamp(roundf(v), 0, 255) cast to `unsigned char`. Same loop order on CPU and GPU.
- Gaussian: sigma derived from size (3->0.8, 5->1.0, 7->1.4 or computed), coefficients normalized to sum 1, built on host, uploaded to `__constant__ float c_kernel[49]` for the optimized kernels (naive reads from a global array).
- Sobel: Gx, Gy 3x3, G = sqrt(Gx^2+Gy^2), clamp 0-255.
- Every CUDA call and kernel launch wrapped in `CUDA_CHECK(...)` (+ `cudaGetLastError` after launches, `cudaDeviceSynchronize` before timing stops).
- Timing: CUDA events for GPU, `std::chrono::high_resolution_clock` for CPU; 1 warm-up run discarded, average of >= 10 runs; report kernel-only AND end-to-end (H2D + kernel + D2H). No file I/O inside timed regions.
- Correctness: every GPU output compared with CPU: max abs diff + mismatch count; <= 1 level is OK.
- Every kernel has a comment block: thread mapping, memory used, sync points.
- Block sizes must be a compile-time/launch parameter (8x8, 16x16, 32x32). Filter size must be selectable at runtime (3/5/7).

## Repo layout
```
src/  main.cu  io_pgm.h  cpu_ref.cpp/.h  gpu_naive.cu  gpu_tiled.cu  verify.h  timing.h  cuda_utils.h
tools/ convert.py  gen_images.py  plot.py
images/ in/  out/
results/ *.csv  plots/
profiling/ *.nsys-rep  screenshots/
docs/ report/  README.md  AI_USAGE.md
Makefile
```

## Steps
| Step | File | Output | Handout days |
|---|---|---|---|
| 01 | 01_setup_cpu.md | I/O, test images, CPU blur + Sobel | 1-2 |
| 02 | 02_naive_cuda.md | naive kernels + verification | 3-5 |
| 03 | 03_tiled_cuda.md | tiled + constant memory | 6-9 |
| 04 | 04_benchmarks.md | all 5 experiments -> CSV + plots | 10-13 |
| 05 | 05_profiling.md | Nsight Systems evidence + analysis | 10-11 |
| 06 | 06_extensions_stage3.md | threshold/hist-eq + 1-2 bonus items | optional |
| 07 | 07_report_viva.md | README, report, AI_USAGE, viva prep | 12-14 |

## Suggested split for the 3 members (contribution statement is graded)
A: CPU + I/O + verification + naive kernels · B: tiled/constant-memory kernels + extensions · C: benchmarks, profiling, plots, report. Everyone reviews and can explain everything.
