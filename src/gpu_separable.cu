#include "gpu_separable.h"

#include "cpu_ref.h"
#include "cuda_utils.h"
#include "gpu_tiled.h"
#include "nvtx_utils.h"
#include "timing.h"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

// Constant memory for normalized 1D Gaussian weights (up to ksize=7).
__constant__ float c_kernel_1d[7];

namespace {

__device__ __forceinline__ unsigned char float_to_u8_dev(float v) {
    float r = roundf(v);
    r = fminf(fmaxf(r, 0.0f), 255.0f);
    return static_cast<unsigned char>(r);
}

/*
 * Kernel: blur_sep_horiz<BX, BY>
 * Thread mapping: 2D grid of (BX x BY) blocks; each thread computes one horizontal
 *                 1D Gaussian pass output at (x, y) into a float intermediate buffer.
 * Tile size:      BY x (BX + 2*R) (1D horizontal halo of radius R = ksize / 2).
 * Halo loading:   All threads cooperatively load the full tile (including left/right halos)
 *                 in a linear strided loop using clamp-to-edge on X and Y before __syncthreads().
 * Memory used:    Reads `in` from global memory into dynamic shared memory (`unsigned char`),
 *                 convolves with __constant__ c_kernel_1d[7], writes `float` to `temp` so
 *                 intermediate precision is preserved before the vertical pass.
 * Sync points:    One __syncthreads() after cooperative load; out-of-bounds return after barrier.
 * Shared memory:  BY * (BX + 2*R) * sizeof(unsigned char) bytes (e.g., 16x16 R=2 -> 320 B).
 */
template <int BX, int BY>
__global__ void blur_sep_horiz(const unsigned char* __restrict__ in,
                               float* __restrict__ temp,
                               int w,
                               int h,
                               int ksize) {
    extern __shared__ unsigned char tile_h[];

    const int radius = ksize / 2;
    const int tile_w = BX + 2 * radius;
    const int tile_h_dim = BY;
    const int tile_elems = tile_w * tile_h_dim;

    const int tile_x0 = static_cast<int>(blockIdx.x) * BX - radius;
    const int tile_y0 = static_cast<int>(blockIdx.y) * BY;

    const int tid = static_cast<int>(threadIdx.y) * BX + static_cast<int>(threadIdx.x);
    constexpr int block_threads = BX * BY;

    for (int idx = tid; idx < tile_elems; idx += block_threads) {
        const int ty = idx / tile_w;
        const int tx = idx % tile_w;
        const int gx = min(max(tile_x0 + tx, 0), w - 1);
        const int gy = min(max(tile_y0 + ty, 0), h - 1);
        tile_h[idx] = in[gy * w + gx];
    }

    __syncthreads();

    const int x = static_cast<int>(blockIdx.x) * BX + static_cast<int>(threadIdx.x);
    const int y = static_cast<int>(blockIdx.y) * BY + static_cast<int>(threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }

    const int srow = static_cast<int>(threadIdx.y) * tile_w;
    const int tx_c = static_cast<int>(threadIdx.x) + radius;
    float acc = 0.0f;

    for (int dx = -radius; dx <= radius; ++dx) {
        const float pixel = static_cast<float>(tile_h[srow + (tx_c + dx)]);
        acc += pixel * c_kernel_1d[dx + radius];
    }

    temp[y * w + x] = acc;
}

/*
 * Kernel: blur_sep_vert<BX, BY>
 * Thread mapping: 2D grid of (BX x BY) blocks; each thread computes one vertical
 *                 1D Gaussian pass output at (x, y) and rounds/clamps to unsigned char.
 * Tile size:      (BY + 2*R) x BX (1D vertical halo of radius R = ksize / 2).
 * Halo loading:   All threads cooperatively load the full float tile (including top/bottom halos)
 *                 in a linear strided loop using clamp-to-edge on X and Y before __syncthreads().
 * Memory used:    Reads `temp` (float) from global memory into dynamic shared memory (`float`),
 *                 convolves with __constant__ c_kernel_1d[7], writes `unsigned char` to `out`.
 * Sync points:    One __syncthreads() after cooperative load; out-of-bounds return after barrier.
 * Shared memory:  (BY + 2*R) * BX * sizeof(float) bytes (e.g., 16x16 R=2 -> 1,280 B; 32x32 R=3 -> 4,864 B).
 */
template <int BX, int BY>
__global__ void blur_sep_vert(const float* __restrict__ temp,
                              unsigned char* __restrict__ out,
                              int w,
                              int h,
                              int ksize) {
    extern __shared__ float tile_v[];

    const int radius = ksize / 2;
    const int tile_w = BX;
    const int tile_h_dim = BY + 2 * radius;
    const int tile_elems = tile_w * tile_h_dim;

    const int tile_x0 = static_cast<int>(blockIdx.x) * BX;
    const int tile_y0 = static_cast<int>(blockIdx.y) * BY - radius;

    const int tid = static_cast<int>(threadIdx.y) * BX + static_cast<int>(threadIdx.x);
    constexpr int block_threads = BX * BY;

    for (int idx = tid; idx < tile_elems; idx += block_threads) {
        const int ty = idx / tile_w;
        const int tx = idx % tile_w;
        const int gx = min(max(tile_x0 + tx, 0), w - 1);
        const int gy = min(max(tile_y0 + ty, 0), h - 1);
        tile_v[idx] = temp[gy * w + gx];
    }

    __syncthreads();

    const int x = static_cast<int>(blockIdx.x) * BX + static_cast<int>(threadIdx.x);
    const int y = static_cast<int>(blockIdx.y) * BY + static_cast<int>(threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }

    const int tx = static_cast<int>(threadIdx.x);
    const int ty_c = static_cast<int>(threadIdx.y) + radius;
    float acc = 0.0f;

    for (int dy = -radius; dy <= radius; ++dy) {
        acc += tile_v[(ty_c + dy) * tile_w + tx] * c_kernel_1d[dy + radius];
    }

    out[y * w + x] = float_to_u8_dev(acc);
}

template <int BX, int BY>
void launch_sep_blur(const unsigned char* d_in,
                     float* d_temp,
                     unsigned char* d_out,
                     int w,
                     int h,
                     int ksize) {
    const int radius = ksize / 2;
    const dim3 block(BX, BY);
    const dim3 grid(static_cast<unsigned int>((w + BX - 1) / BX),
                    static_cast<unsigned int>((h + BY - 1) / BY));

    const std::size_t smem_h =
        static_cast<std::size_t>(BY) *
        static_cast<std::size_t>(BX + 2 * radius) *
        sizeof(unsigned char);
    blur_sep_horiz<BX, BY><<<grid, block, smem_h>>>(d_in, d_temp, w, h, ksize);
    CUDA_CHECK_LAST();

    const std::size_t smem_v =
        static_cast<std::size_t>(BY + 2 * radius) *
        static_cast<std::size_t>(BX) *
        sizeof(float);
    blur_sep_vert<BX, BY><<<grid, block, smem_v>>>(d_temp, d_out, w, h, ksize);
    CUDA_CHECK_LAST();
}

void dispatch_sep_blur(const unsigned char* d_in,
                       float* d_temp,
                       unsigned char* d_out,
                       int w,
                       int h,
                       int ksize,
                       int block_size) {
    switch (block_size) {
        case 8:  launch_sep_blur<8, 8>(d_in, d_temp, d_out, w, h, ksize); break;
        case 16: launch_sep_blur<16, 16>(d_in, d_temp, d_out, w, h, ksize); break;
        case 32: launch_sep_blur<32, 32>(d_in, d_temp, d_out, w, h, ksize); break;
        default:
            throw std::invalid_argument(
                "Unsupported separable block size (expected 8, 16, or 32): " +
                std::to_string(block_size));
    }
}

} // namespace

GpuPipelineTiming run_pipeline_separable_gpu(const unsigned char* h_in,
                                             unsigned char* h_blur_out,
                                             unsigned char* h_edges_out,
                                             int w,
                                             int h,
                                             int ksize,
                                             int block_size,
                                             int runs) {
    const std::vector<float> h_kernel_1d = build_gaussian_kernel_1d(ksize);
    const std::size_t num_pixels =
        static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    const std::size_t img_bytes = num_pixels * sizeof(unsigned char);
    const std::size_t temp_bytes = num_pixels * sizeof(float);

    {
        NVTX_RANGE("Sep_ConstUpload");
        CUDA_CHECK(cudaMemcpyToSymbol(
            c_kernel_1d, h_kernel_1d.data(), h_kernel_1d.size() * sizeof(float)));
    }

    unsigned char* d_in = nullptr;
    float* d_temp = nullptr;
    unsigned char* d_blur = nullptr;
    unsigned char* d_edges = nullptr;

    CUDA_CHECK(cudaMalloc(&d_in, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));
    CUDA_CHECK(cudaMalloc(&d_blur, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_edges, img_bytes));

    // 1 warm-up run (discarded).
    {
        NVTX_RANGE("Sep_Warmup");
        CUDA_CHECK(cudaMemcpy(d_in, h_in, img_bytes, cudaMemcpyHostToDevice));
        dispatch_sep_blur(d_in, d_temp, d_blur, w, h, ksize, block_size);
        launch_sobel_tiled_stream(d_blur, d_edges, w, h, block_size, 0);
        CUDA_CHECK(cudaMemcpy(h_blur_out, d_blur, img_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_edges_out, d_edges, img_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    GpuEventTimer e2e_timer;
    GpuEventTimer h2d_timer;
    GpuEventTimer blur_timer;
    GpuEventTimer sobel_timer;
    GpuEventTimer d2h_timer;

    std::vector<double> blur_s, sobel_s, kern_s, h2d_s, d2h_s, e2e_s;
    blur_s.reserve(static_cast<std::size_t>(runs));
    sobel_s.reserve(static_cast<std::size_t>(runs));
    kern_s.reserve(static_cast<std::size_t>(runs));
    h2d_s.reserve(static_cast<std::size_t>(runs));
    d2h_s.reserve(static_cast<std::size_t>(runs));
    e2e_s.reserve(static_cast<std::size_t>(runs));

    for (int r = 0; r < runs; ++r) {
        NVTX_RANGE("Sep_TimedRun");
        e2e_timer.record_start();

        {
            NVTX_RANGE("Sep_H2D");
            h2d_timer.record_start();
            CUDA_CHECK(cudaMemcpy(d_in, h_in, img_bytes, cudaMemcpyHostToDevice));
            h2d_timer.record_stop();
        }

        {
            NVTX_RANGE("Sep_BlurKernels");
            blur_timer.record_start();
            dispatch_sep_blur(d_in, d_temp, d_blur, w, h, ksize, block_size);
            blur_timer.record_stop();
        }

        {
            NVTX_RANGE("Sep_SobelKernel");
            sobel_timer.record_start();
            launch_sobel_tiled_stream(d_blur, d_edges, w, h, block_size, 0);
            sobel_timer.record_stop();
        }

        {
            NVTX_RANGE("Sep_D2H");
            d2h_timer.record_start();
            CUDA_CHECK(cudaMemcpy(h_blur_out, d_blur, img_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_edges_out, d_edges, img_bytes, cudaMemcpyDeviceToHost));
            d2h_timer.record_stop();
        }

        e2e_timer.record_stop();
        CUDA_CHECK(cudaDeviceSynchronize());

        const double b_ms = static_cast<double>(blur_timer.elapsed_ms());
        const double s_ms = static_cast<double>(sobel_timer.elapsed_ms());
        blur_s.push_back(b_ms);
        sobel_s.push_back(s_ms);
        kern_s.push_back(b_ms + s_ms);
        h2d_s.push_back(static_cast<double>(h2d_timer.elapsed_ms()));
        d2h_s.push_back(static_cast<double>(d2h_timer.elapsed_ms()));
        e2e_s.push_back(static_cast<double>(e2e_timer.elapsed_ms()));
    }

    CUDA_CHECK(cudaFree(d_edges));
    CUDA_CHECK(cudaFree(d_blur));
    CUDA_CHECK(cudaFree(d_temp));
    CUDA_CHECK(cudaFree(d_in));

    GpuPipelineTiming timing;
    double unused_std = 0.0;
    compute_mean_std(blur_s, timing.blur_kernel_ms, unused_std);
    compute_mean_std(sobel_s, timing.sobel_kernel_ms, unused_std);
    compute_mean_std(kern_s, timing.total_kernel_ms, timing.total_kernel_std_ms);
    compute_mean_std(h2d_s, timing.h2d_ms, unused_std);
    compute_mean_std(d2h_s, timing.d2h_ms, unused_std);
    compute_mean_std(e2e_s, timing.end_to_end_ms, timing.end_to_end_std_ms);
    return timing;
}
