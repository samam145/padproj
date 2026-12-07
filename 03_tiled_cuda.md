# Step 03 — Shared-memory tiling + constant memory

## Tasks
1. `gpu_tiled.cu`: `blur_tiled` for radius R = 1,2,3 (ksize 3/5/7). Shared tile of size `(BY+2R) x (BX+2R)`; every thread cooperatively loads multiple elements in a strided loop so **all halo cells including corners** are loaded (clamp-to-edge for out-of-image coordinates). `__syncthreads()` after loading, before compute. Compute from shared memory only.
2. Coefficients in `__constant__ float c_kernel[49]`, uploaded with `cudaMemcpyToSymbol` once per ksize.
3. `sobel_tiled` with R=1, same loading pattern, Sobel weights hard-coded as constants.
4. Make BX, BY template parameters or macros so 8/16/32 can be tested; use dynamic shared memory or a max-size static array and document the choice.
5. Add `--mode tiled` and verify against CPU exactly as in step 02.
6. Comment block on each kernel: thread mapping, tile size, how halo is loaded, sync points, bytes of shared memory used.

## Done when
- [ ] Tiled == CPU (max diff <= 1) for sizes 16x16, 1001x777, 4096x4096, all ksizes, all block sizes, all image types.
- [ ] `compute-sanitizer --tool racecheck` and memcheck clean.
- [ ] You can draw the tile + halo on paper and explain each load.

## Common bugs to ask the agent to double-check
Missing corner halos; reading shared tile before the barrier; halo loaded with wrong clamp; block 32x32 with R=3 shared memory indexing.
