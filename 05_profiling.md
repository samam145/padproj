# Step 05 — Nsight Systems profiling (do this on the lab machine)

## Tasks
1. Add NVTX ranges (`nvtx3`) around H2D, each kernel, D2H, and CPU phases so the timeline is readable.
2. Profile the full app, naive and tiled, 2048x2048, ksize 5:
   `nsys profile -o profiling/naive --trace=cuda,nvtx,osrt ./pipeline --mode naive ...`
   `nsys profile -o profiling/tiled --trace=cuda,nvtx,osrt ./pipeline --mode tiled ...`
3. Export tables: `nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum profiling/naive.nsys-rep` (same for tiled) -> save to `profiling/*.txt`.
4. Screenshots of both timelines with CUDA API, memcpy and kernel rows visible -> `profiling/screenshots/`.
5. Optional: `ncu --set full` on one kernel for achieved bandwidth/occupancy to support the memory-bound claim.

## Analysis you must write yourself (>= 1 paragraph)
Which part dominates? Memory-bound or compute-bound (use arithmetic intensity: FLOPs per byte for a 5x5 blur)? How do transfers limit speedup? What would you change next (pinned memory, streams, fusion, separable blur)?

## Done when
- [ ] .nsys-rep files for both versions, table of kernel and memcpy times, screenshots.
