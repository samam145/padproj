# AI Usage Disclosure

In accordance with the course policy requiring full acknowledgment of AI-assisted work, this document records how AI tools were used throughout the project.

## Tool Used
- **Google Antigravity (Gemini)** — used as an interactive coding, debugging, and documentation assistant inside the project workspace.

## Scope of AI Assistance by Step

| Step | AI Assistance | Human Verification & Ownership |
|---|---|---|
| **01 — Setup, I/O & CPU Baseline** | Generated initial boilerplate for `io_pgm.h`, `cpu_ref.cpp`, `main.cu`, `Makefile`, `tools/convert.py`, and `tools/gen_images.py` per our `AGENTS.md` specification. | Verified 0-warning build, visually inspected blur/Sobel outputs across all 3 image types, and hand-verified `16×16` clamp-to-edge border pixel math. |
| **02 — Naive CUDA & Verification** | Drafted `gpu_naive.cu`, `verify.h`, and `GpuEventTimer` in `timing.h`; fixed Linux GCC `<cmath>` overloads and diagnosed the `--fmad=false` 1-ULP rounding discrepancy. | Executed all 24 verification runs and `compute-sanitizer` on Google Colab Tesla T4; confirmed `max_diff=0` and 0 memory errors. |
| **03 — Tiled & Constant-Memory CUDA** | Drafted templated `blur_tiled<BX,BY>` / `sobel_tiled<BX,BY>` with dynamic shared memory and `__constant__ float c_kernel[49]`. | Executed all 50 verification runs (`16×16`, `512`, `1001×777`, `4096`) and `compute-sanitizer` (`memcheck` + `racecheck`) on Colab T4; verified 0 errors/hazards. |
| **04 — Benchmark Suite & Plotting** | Generated `--mode bench` CSV harness, `blur_tiled_global` ablation kernel, and headless `tools/plot.py`. | Ran `make bench && python3 tools/plot.py` on Colab T4, validated all 63 CSV rows (`max_diff=0`) and inspected all 6 plots. |
| **05 — Profiling** | Drafted `nvtx_utils.h`, `--mode profile` occupancy queries, `tools/profile_colab.sh`, and `tools/analyze_profile.py`. | Executed `nsys`, `ncu --set full`, and `ptxas` on Colab T4; inspected hardware counters and extracted profiling insights. |
| **06 — Stage 3 & Bonus Extensions** | Drafted `gpu_stage3.cu`, `gpu_separable.cu`, `gpu_streams.cu`, `gaussian_blur_separable_cpu`, and `tools/plot_ext.py`; fixed `extern __shared__` symbol collision. | Compiled with 0 warnings on Colab T4, ran `compute-sanitizer` (`memcheck` + `racecheck`), and verified all 29 extension benchmark rows. |
| **07 — Documentation & Viva Prep** | Formatted `README.md`, `docs/report/REPORT.md`, and `docs/VIVA_PREP.md` directly from our verified CSV and profiling outputs. | Team members review, edit, and take full responsibility for all interpretations, code explanations, and individual viva defense. |

## Integrity Statement
- **No numbers were fabricated or estimated**: every timing, speedup, register count, occupancy, bandwidth, and hardware-counter figure in the report and README is taken verbatim from our recorded Tesla T4 runs in `results/` and `profiling/`.
- Every team member has read the source code, understands the algorithms and CUDA memory/synchronization mechanics, and is prepared to explain every line during the individual viva.
