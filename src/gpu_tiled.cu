#include "gpu_tiled.h"

#include "cpu_ref.h"
#include "cuda_utils.h"
#include "timing.h"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

// Constant memory for normalized 2D Gaussian filter weights (up to 7x7 = 49 floats).
__constant__ float c_kernel[49];

namespace {

__device__ __forceinline__ unsigned char float_to_u8_dev(float v) {
    float r = roundf(v);
    r = fminf(fmaxf(r, 0.0f), 255.0f);
    return static_cast<unsigned char>(r);
}

/*
 * Kernel: blur_tiled<BX, BY>
 * Thread mapping: 2D grid of (BX x BY) blocks; each thread computes one output pixel
 *                 (x, y) = (blockIdx.x * BX + threadIdx.x, blockIdx.y * BY + threadIdx.y).
 *                 All threads participate in halo loading before any bounds return.
 * Tile size:      (BY + 2*R) x (BX + 2*R) where R = ksize / 2 (R in {1, 2, 3}).
 * Halo loading:   Every thread cooperatively loads tile elements in a linear strided loop
 *                 (idx = tid; idx < tile_w * tile_h; idx += BX * BY), covering interior,
 *                 edge halos, and all 4 corner halos with clamp-to-edge on global coords.
 * Memory used:    Reads input pixels from global memory into dynamic shared memory once,
 *                 then computes exclusively from shared memory + __constant__ c_kernel[49].
 *                 Writes output pixel to global memory (`out`).
 * Sync points:    One __syncthreads() after cooperative tile load and before convolution.
 *                 Out-of-bounds threads (x >= w || y >= h) return only AFTER __syncthreads().
 * Shared memory:  Dynamic shared memory = (BX + 2*R) * (BY + 2*R) * sizeof(unsigned char) bytes
 *                 (e.g., 16x16 R=2 -> 400 B; 32x32 R=3 -> 1,444 B). Dynamic allocation sizes
 *                 shared memory tightly to each (BX, BY, R) launch configuration.
 */
template <int BX, int BY>
__global__ void blur_tiled(const unsigned char* __restrict__ in,
                           unsigned char* __restrict__ out,
                           int w,
                           int h,
                           int ksize) {
    extern __shared__ unsigned char tile[];

    const int radius = ksize / 2;
    const int tile_w = BX + 2 * radius;
    const int tile_h = BY + 2 * radius;
    const int tile_elems = tile_w * tile_h;

    const int tile_x0 = static_cast<int>(blockIdx.x) * BX - radius;
    const int tile_y0 = static_cast<int>(blockIdx.y) * BY - radius;

    const int tid = static_cast<int>(threadIdx.y) * BX + static_cast<int>(threadIdx.x);
    constexpr int block_threads = BX * BY;

    // Cooperative strided load of interior + all halos (including corners).
    for (int idx = tid; idx < tile_elems; idx += block_threads) {
        const int ty = idx / tile_w;
        const int tx = idx % tile_w;
        const int gx = min(max(tile_x0 + tx, 0), w - 1);
        const int gy = min(max(tile_y0 + ty, 0), h - 1);
        tile[idx] = in[gy * w + gx];
    }

    __syncthreads();

    const int x = static_cast<int>(blockIdx.x) * BX + static_cast<int>(threadIdx.x);
    const int y = static_cast<int>(blockIdx.y) * BY + static_cast<int>(threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }

    const int tx_c = static_cast<int>(threadIdx.x) + radius;
    const int ty_c = static_cast<int>(threadIdx.y) + radius;
    float acc = 0.0f;

    for (int dy = -radius; dy <= radius; ++dy) {
        const int srow = (ty_c + dy) * tile_w;
        const int krow = (dy + radius) * ksize;
        for (int dx = -radius; dx <= radius; ++dx) {
            const float pixel = static_cast<float>(tile[srow + (tx_c + dx)]);
            acc += pixel * c_kernel[krow + (dx + radius)];
        }
    }

    out[y * w + x] = float_to_u8_dev(acc);
}

/*
 * Kernel: sobel_tiled<BX, BY>
 * Thread mapping: 2D grid of (BX x BY) blocks; each thread computes one output pixel
 *                 (x, y) = (blockIdx.x * BX + threadIdx.x, blockIdx.y * BY + threadIdx.y).
 *                 All threads participate in halo loading before any bounds return.
 * Tile size:      (BY + 2) x (BX + 2) (fixed halo radius R = 1 for 3x3 Sobel).
 * Halo loading:   Same cooperative strided loop as blur_tiled, covering interior, edge halos,
 *                 and all 4 corner halos with clamp-to-edge on global coordinates.
 * Memory used:    Reads blurred input pixels from global memory into dynamic shared memory,
 *                 computes Gx and Gy from shared memory using hard-coded 3x3 Sobel constants
 *                 in registers, and writes edge magnitude to global memory (`out`).
 * Sync points:    One __syncthreads() after cooperative tile load and before Sobel compute.
 *                 Out-of-bounds threads (x >= w || y >= h) return only AFTER __syncthreads().
 * Shared memory:  Dynamic shared memory = (BX + 2) * (BY + 2) * sizeof(unsigned char) bytes
 *                 (8x8 -> 100 B; 16x16 -> 324 B; 32x32 -> 1,156 B).
 */
template <int BX, int BY>
__global__ void sobel_tiled(const unsigned char* __restrict__ in,
                            unsigned char* __restrict__ out,
                            int w,
                            int h) {
    extern __shared__ unsigned char tile[];

    constexpr int radius = 1;
    constexpr int tile_w = BX + 2 * radius;
    constexpr int tile_h = BY + 2 * radius;
    constexpr int tile_elems = tile_w * tile_h;

    const int tile_x0 = static_cast<int>(blockIdx.x) * BX - radius;
    const int tile_y0 = static_cast<int>(blockIdx.y) * BY - radius;

    const int tid = static_cast<int>(threadIdx.y) * BX + static_cast<int>(threadIdx.x);
    constexpr int block_threads = BX * BY;

    // Cooperative strided load of interior + 1-pixel halo (including corners).
    for (int idx = tid; idx < tile_elems; idx += block_threads) {
        const int ty = idx / tile_w;
        const int tx = idx % tile_w;
        const int gx = min(max(tile_x0 + tx, 0), w - 1);
        const int gy = min(max(tile_y0 + ty, 0), h - 1);
        tile[idx] = in[gy * w + gx];
    }

    __syncthreads();

    const int x = static_cast<int>(blockIdx.x) * BX + static_cast<int>(threadIdx.x);
    const int y = static_cast<int>(blockIdx.y) * BY + static_cast<int>(threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }

    const float kGx[3][3] = {
        {-1.0f, 0.0f, 1.0f},
        {-2.0f, 0.0f, 2.0f},
        {-1.0f, 0.0f, 1.0f}
    };
    const float kGy[3][3] = {
        {-1.0f, -2.0f, -1.0f},
        { 0.0f,  0.0f,  0.0f},
        { 1.0f,  2.0f,  1.0f}
    };

    const int tx_c = static_cast<int>(threadIdx.x) + radius;
    const int ty_c = static_cast<int>(threadIdx.y) + radius;
    float gx = 0.0f;
    float gy = 0.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        const int srow = (ty_c + dy) * tile_w;
        for (int dx = -1; dx <= 1; ++dx) {
            const float pixel = static_cast<float>(tile[srow + (tx_c + dx)]);
            gx += pixel * kGx[dy + 1][dx + 1];
            gy += pixel * kGy[dy + 1][dx + 1];
        }
    }

    const float mag = sqrtf(gx * gx + gy * gy);
    out[y * w + x] = float_to_u8_dev(mag);
}

template <int BX, int BY>
void launch_blur_tiled(const unsigned char* d_in,
                       unsigned char* d_out,
                       int w,
                       int h,
                       int ksize) {
    const int radius = ksize / 2;
    const dim3 block(BX, BY);
    const dim3 grid(static_cast<unsigned int>((w + BX - 1) / BX),
                    static_cast<unsigned int>((h + BY - 1) / BY));
    const std::size_t smem_bytes =
        static_cast<std::size_t>(BX + 2 * radius) *
        static_cast<std::size_t>(BY + 2 * radius) *
        sizeof(unsigned char);

    blur_tiled<BX, BY><<<grid, block, smem_bytes>>>(d_in, d_out, w, h, ksize);
    CUDA_CHECK_LAST();
}

template <int BX, int BY>
void launch_sobel_tiled(const unsigned char* d_in,
                        unsigned char* d_out,
                        int w,
                        int h) {
    const dim3 block(BX, BY);
    const dim3 grid(static_cast<unsigned int>((w + BX - 1) / BX),
                    static_cast<unsigned int>((h + BY - 1) / BY));
    const std::size_t smem_bytes =
        static_cast<std::size_t>(BX + 2) *
        static_cast<std::size_t>(BY + 2) *
        sizeof(unsigned char);

    sobel_tiled<BX, BY><<<grid, block, smem_bytes>>>(d_in, d_out, w, h);
    CUDA_CHECK_LAST();
}

void dispatch_blur_tiled(const unsigned char* d_in,
                         unsigned char* d_out,
                         int w,
                         int h,
                         int ksize,
                         int block_size) {
    switch (block_size) {
        case 8:  launch_blur_tiled<8, 8>(d_in, d_out, w, h, ksize); break;
        case 16: launch_blur_tiled<16, 16>(d_in, d_out, w, h, ksize); break;
        case 32: launch_blur_tiled<32, 32>(d_in, d_out, w, h, ksize); break;
        default:
            throw std::invalid_argument(
                "Unsupported tiled block size (expected 8, 16, or 32): " +
                std::to_string(block_size));
    }
}

void dispatch_sobel_tiled(const unsigned char* d_in,
                          unsigned char* d_out,
                          int w,
                          int h,
                          int block_size) {
    switch (block_size) {
        case 8:  launch_sobel_tiled<8, 8>(d_in, d_out, w, h); break;
        case 16: launch_sobel_tiled<16, 16>(d_in, d_out, w, h); break;
        case 32: launch_sobel_tiled<32, 32>(d_in, d_out, w, h); break;
        default:
            throw std::invalid_argument(
                "Unsupported tiled block size (expected 8, 16, or 32): " +
                std::to_string(block_size));
    }
}

} // namespace

GpuPipelineTiming run_pipeline_tiled_gpu(const unsigned char* h_in,
                                         unsigned char* h_blur_out,
                                         unsigned char* h_edges_out,
                                         int w,
                                         int h,
                                         int ksize,
                                         int block_size,
                                         int runs) {
    const std::vector<float> h_kernel = build_gaussian_kernel(ksize);
    const std::size_t img_bytes =
        static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * sizeof(unsigned char);
    const std::size_t kernel_bytes = h_kernel.size() * sizeof(float);

    // Upload Gaussian weights to constant memory once per ksize.
    CUDA_CHECK(cudaMemcpyToSymbol(c_kernel, h_kernel.data(), kernel_bytes));

    unsigned char* d_in = nullptr;
    unsigned char* d_blur = nullptr;
    unsigned char* d_edges = nullptr;

    CUDA_CHECK(cudaMalloc(&d_in, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_blur, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_edges, img_bytes));

    // 1 warm-up run (discarded from timing).
    CUDA_CHECK(cudaMemcpy(d_in, h_in, img_bytes, cudaMemcpyHostToDevice));
    dispatch_blur_tiled(d_in, d_blur, w, h, ksize, block_size);
    dispatch_sobel_tiled(d_blur, d_edges, w, h, block_size);
    CUDA_CHECK(cudaMemcpy(h_blur_out, d_blur, img_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_edges_out, d_edges, img_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed runs (no file I/O inside timed regions).
    GpuEventTimer e2e_timer;
    GpuEventTimer blur_timer;
    GpuEventTimer sobel_timer;

    double blur_total_ms = 0.0;
    double sobel_total_ms = 0.0;
    double e2e_total_ms = 0.0;

    for (int r = 0; r < runs; ++r) {
        e2e_timer.record_start();

        CUDA_CHECK(cudaMemcpy(d_in, h_in, img_bytes, cudaMemcpyHostToDevice));

        blur_timer.record_start();
        dispatch_blur_tiled(d_in, d_blur, w, h, ksize, block_size);
        blur_timer.record_stop();

        sobel_timer.record_start();
        dispatch_sobel_tiled(d_blur, d_edges, w, h, block_size);
        sobel_timer.record_stop();

        CUDA_CHECK(cudaMemcpy(h_blur_out, d_blur, img_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_edges_out, d_edges, img_bytes, cudaMemcpyDeviceToHost));

        e2e_timer.record_stop();
        CUDA_CHECK(cudaDeviceSynchronize());

        blur_total_ms += static_cast<double>(blur_timer.elapsed_ms());
        sobel_total_ms += static_cast<double>(sobel_timer.elapsed_ms());
        e2e_total_ms += static_cast<double>(e2e_timer.elapsed_ms());
    }

    CUDA_CHECK(cudaFree(d_edges));
    CUDA_CHECK(cudaFree(d_blur));
    CUDA_CHECK(cudaFree(d_in));

    GpuPipelineTiming timing;
    timing.blur_kernel_ms = blur_total_ms / static_cast<double>(runs);
    timing.sobel_kernel_ms = sobel_total_ms / static_cast<double>(runs);
    timing.total_kernel_ms = timing.blur_kernel_ms + timing.sobel_kernel_ms;
    timing.end_to_end_ms = e2e_total_ms / static_cast<double>(runs);
    return timing;
}
