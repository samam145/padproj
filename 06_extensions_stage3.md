# Step 06 — Stage 3 + bonus (only after steps 01-05 are fully done)

Pick based on time left; bonus is capped at +2 marks total.
1. **Stage 3 (recommended)**: threshold kernel (CPU/naive/GPU), tiny and safe.
2. **Separable Gaussian**: two 1D passes (row then column), tiled with 1D halo; compare against 2D in the size/filter experiments. Best value for effort.
3. **Kernel fusion blur+Sobel**: one kernel, halo = R+1, measure saved global traffic.
4. **Pinned memory + streams**: batch of 16+ images, `cudaMallocHost`, 2-3 streams, show overlap in Nsight timeline.
5. **Histogram equalization**: shared-memory privatized 256-bin histogram + atomics, then CDF + LUT kernel.
6. **OpenCV/NPP comparison**: only if installed on lab machine.

Each extension: separate file, separate `--mode`, verified against CPU, benchmarked with the same harness.
