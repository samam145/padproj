# Step 02 — Naive CUDA kernels + verification

## Tasks
1. `gpu_naive.cu`: `blur_naive<<<grid,block>>>` and `sobel_naive<<<grid,block>>>`, one thread per output pixel, all reads from global memory, clamp-to-edge via `min(max(x,0),w-1)`. Grid = `ceil(w/bx) x ceil(h/by)`, guard `if (x>=w||y>=h) return;`.
2. Host wrappers that do: cudaMalloc, H2D, launch, D2H, free, with separate event timers for kernel-only and end-to-end.
3. `verify.h`: compare GPU vs CPU -> max abs diff and mismatch count (diff > 0 counts as mismatch; also report count with diff > 1 as "errors").
4. CLI: `--mode naive`, `--block 16`, `--verify`.
5. Run on 16x16, 1001x777, 512x512 for all three kernel sizes and all test images.

## Done when
- [ ] max diff <= 1 everywhere, 0 pixels with diff > 1.
- [ ] Odd-size 1001x777 works (no out-of-bounds, no garbage on right/bottom edge).
- [ ] Run `compute-sanitizer ./pipeline ...` with no errors.
- [ ] You can explain the thread-to-pixel mapping and why the grid is rounded up.
