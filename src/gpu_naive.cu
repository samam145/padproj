#include "gpu_naive.h"

#include "cpu_ref.h"
#include "cuda_utils.h"
#include "timing.h"

#include <cstddef>
#include <vector>

namespace {

__device__ __forceinline__ unsigned char float_to_u8_dev(float v) {
    float r = roundf(v);
    r = fminf(fmaxf(r, 0.0f), 255.0f);
    return static_cast<unsigned char>(r);
}

/*
 * Kernel: blur_naive
 * Thread mapping: 2D grid of 2D blocks; each thread computes one output pixel
 *                 (x, y) = (blockIdx.x * blockDim.x + threadIdx.x,
 *                           blockIdx.y * blockDim.y + threadIdx.y).
 *                 Threads with x >= w or y >= h exit immediately.
 * Memory used:    Reads input image (`in`) and normalized Gaussian weights
 *                 (`kernel`) directly from global memory; writes result to
 *                 global memory (`out`). Accumulator held in register (`float`).
 * Sync points:    None (no shared memory or inter-thread data dependencies).
 */
__global__ void blur_naive(const unsigned char* __restrict__ in,
                           unsigned char* __restrict__ out,
                           const float* __restrict__ kernel,
                           int w,
                           int h,
                           int ksize) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }

    const int radius = ksize / 2;
    float acc = 0.0f;

    for (int dy = -radius; dy <= radius; ++dy) {
        const int sy = min(max(y + dy, 0), h - 1);
        const int krow = (dy + radius) * ksize;
        for (int dx = -radius; dx <= radius; ++dx) {
            const int sx = min(max(x + dx, 0), w - 1);
            const float pixel = static_cast<float>(in[sy * w + sx]);
            acc += pixel * kernel[krow + (dx + radius)];
        }
    }

    out[y * w + x] = float_to_u8_dev(acc);
}

/*
 * Kernel: sobel_naive
 * Thread mapping: 2D grid of 2D blocks; each thread computes one output pixel
 *                 (x, y) = (blockIdx.x * blockDim.x + threadIdx.x,
 *                           blockIdx.y * blockDim.y + threadIdx.y).
 *                 Threads with x >= w or y >= h exit immediately.
 * Memory used:    Reads blurred input image (`in`) from global memory; writes
 *                 edge magnitude to global memory (`out`). 3x3 Sobel weights
 *                 and gx/gy accumulators live in registers.
 * Sync points:    None (no shared memory or inter-thread data dependencies).
 */
__global__ void sobel_naive(const unsigned char* __restrict__ in,
                            unsigned char* __restrict__ out,
                            int w,
                            int h) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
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

    float gx = 0.0f;
    float gy = 0.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        const int sy = min(max(y + dy, 0), h - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            const int sx = min(max(x + dx, 0), w - 1);
            const float pixel = static_cast<float>(in[sy * w + sx]);
            gx += pixel * kGx[dy + 1][dx + 1];
            gy += pixel * kGy[dy + 1][dx + 1];
        }
    }

    const float mag = sqrtf(gx * gx + gy * gy);
    out[y * w + x] = float_to_u8_dev(mag);
}

} // namespace

GpuPipelineTiming run_pipeline_naive_gpu(const unsigned char* h_in,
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

    unsigned char* d_in = nullptr;
    unsigned char* d_blur = nullptr;
    unsigned char* d_edges = nullptr;
    float* d_kernel = nullptr;

    CUDA_CHECK(cudaMalloc(&d_in, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_blur, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_edges, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_kernel, kernel_bytes));

    const dim3 block(static_cast<unsigned int>(block_size),
                     static_cast<unsigned int>(block_size));
    const dim3 grid(static_cast<unsigned int>((w + block_size - 1) / block_size),
                    static_cast<unsigned int>((h + block_size - 1) / block_size));

    // 1 warm-up run (discarded from timing).
    CUDA_CHECK(cudaMemcpy(d_in, h_in, img_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kernel, h_kernel.data(), kernel_bytes, cudaMemcpyHostToDevice));
    blur_naive<<<grid, block>>>(d_in, d_blur, d_kernel, w, h, ksize);
    CUDA_CHECK_LAST();
    sobel_naive<<<grid, block>>>(d_blur, d_edges, w, h);
    CUDA_CHECK_LAST();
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
        CUDA_CHECK(cudaMemcpy(d_kernel, h_kernel.data(), kernel_bytes, cudaMemcpyHostToDevice));

        blur_timer.record_start();
        blur_naive<<<grid, block>>>(d_in, d_blur, d_kernel, w, h, ksize);
        CUDA_CHECK_LAST();
        blur_timer.record_stop();

        sobel_timer.record_start();
        sobel_naive<<<grid, block>>>(d_blur, d_edges, w, h);
        CUDA_CHECK_LAST();
        sobel_timer.record_stop();

        CUDA_CHECK(cudaMemcpy(h_blur_out, d_blur, img_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_edges_out, d_edges, img_bytes, cudaMemcpyDeviceToHost));

        e2e_timer.record_stop();
        CUDA_CHECK(cudaDeviceSynchronize());

        blur_total_ms += static_cast<double>(blur_timer.elapsed_ms());
        sobel_total_ms += static_cast<double>(sobel_timer.elapsed_ms());
        e2e_total_ms += static_cast<double>(e2e_timer.elapsed_ms());
    }

    CUDA_CHECK(cudaFree(d_kernel));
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
