# Global rules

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
