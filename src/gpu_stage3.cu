#include "gpu_stage3.h"

#include "cuda_utils.h"
#include "gpu_tiled.h"
#include "nvtx_utils.h"
#include "timing.h"

#include <cstddef>
#include <vector>

namespace {

/*
 * Kernel: threshold_gpu
 * Thread mapping: 2D grid of (block_size x block_size) blocks; each thread maps to
 *                 one pixel (x, y) = (blockIdx.x * blockDim.x + threadIdx.x,
 *                                     blockIdx.y * blockDim.y + threadIdx.y).
 *                 Threads with x >= w or y >= h exit immediately.
 * Memory used:    Coalesced 1-byte global memory read from `in` (Sobel edges) and
 *                 coalesced 1-byte global memory write to `out` (binary mask 0/255).
 * Sync points:    None (embarrassingly parallel pointwise threshold).
 */
__global__ void threshold_gpu(const unsigned char* __restrict__ in,
                              unsigned char* __restrict__ out,
                              int w,
                              int h,
                              unsigned char thresh) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) {
        return;
    }
    const int idx = y * w + x;
    out[idx] = (in[idx] >= thresh) ? static_cast<unsigned char>(255)
                                   : static_cast<unsigned char>(0);
}

} // namespace

Stage3Timing run_pipeline_stage3_gpu(const unsigned char* h_in,
                                     unsigned char* h_blur_out,
                                     unsigned char* h_edges_out,
                                     unsigned char* h_thresh_out,
                                     int w,
                                     int h,
                                     int ksize,
                                     int block_size,
                                     unsigned char thresh,
                                     int runs) {
    const std::size_t img_bytes =
        static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * sizeof(unsigned char);

    upload_gaussian_const_2d(ksize);

    unsigned char* d_in = nullptr;
    unsigned char* d_blur = nullptr;
    unsigned char* d_edges = nullptr;
    unsigned char* d_thresh = nullptr;

    CUDA_CHECK(cudaMalloc(&d_in, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_blur, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_edges, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_thresh, img_bytes));

    const dim3 block(static_cast<unsigned int>(block_size),
                     static_cast<unsigned int>(block_size));
    const dim3 grid(static_cast<unsigned int>((w + block_size - 1) / block_size),
                    static_cast<unsigned int>((h + block_size - 1) / block_size));

    // 1 warm-up run (discarded).
    {
        NVTX_RANGE("Stage3_Warmup");
        CUDA_CHECK(cudaMemcpy(d_in, h_in, img_bytes, cudaMemcpyHostToDevice));
        launch_blur_tiled_stream(d_in, d_blur, w, h, ksize, block_size, 0);
        launch_sobel_tiled_stream(d_blur, d_edges, w, h, block_size, 0);
        threshold_gpu<<<grid, block>>>(d_edges, d_thresh, w, h, thresh);
        CUDA_CHECK_LAST();
        CUDA_CHECK(cudaMemcpy(h_blur_out, d_blur, img_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_edges_out, d_edges, img_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_thresh_out, d_thresh, img_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    GpuEventTimer e2e_timer;
    GpuEventTimer h2d_timer;
    GpuEventTimer blur_timer;
    GpuEventTimer sobel_timer;
    GpuEventTimer thresh_timer;
    GpuEventTimer d2h_timer;

    std::vector<double> blur_s, sobel_s, thresh_s, kern_s, h2d_s, d2h_s, e2e_s;
    blur_s.reserve(static_cast<std::size_t>(runs));
    sobel_s.reserve(static_cast<std::size_t>(runs));
    thresh_s.reserve(static_cast<std::size_t>(runs));
    kern_s.reserve(static_cast<std::size_t>(runs));
    h2d_s.reserve(static_cast<std::size_t>(runs));
    d2h_s.reserve(static_cast<std::size_t>(runs));
    e2e_s.reserve(static_cast<std::size_t>(runs));

    for (int r = 0; r < runs; ++r) {
        NVTX_RANGE("Stage3_TimedRun");
        e2e_timer.record_start();

        {
            NVTX_RANGE("Stage3_H2D");
            h2d_timer.record_start();
            CUDA_CHECK(cudaMemcpy(d_in, h_in, img_bytes, cudaMemcpyHostToDevice));
            h2d_timer.record_stop();
        }

        {
            NVTX_RANGE("Stage3_BlurKernel");
            blur_timer.record_start();
            launch_blur_tiled_stream(d_in, d_blur, w, h, ksize, block_size, 0);
            blur_timer.record_stop();
        }

        {
            NVTX_RANGE("Stage3_SobelKernel");
            sobel_timer.record_start();
            launch_sobel_tiled_stream(d_blur, d_edges, w, h, block_size, 0);
            sobel_timer.record_stop();
        }

        {
            NVTX_RANGE("Stage3_ThresholdKernel");
            thresh_timer.record_start();
            threshold_gpu<<<grid, block>>>(d_edges, d_thresh, w, h, thresh);
            CUDA_CHECK_LAST();
            thresh_timer.record_stop();
        }

        {
            NVTX_RANGE("Stage3_D2H");
            d2h_timer.record_start();
            CUDA_CHECK(cudaMemcpy(h_blur_out, d_blur, img_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_edges_out, d_edges, img_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_thresh_out, d_thresh, img_bytes, cudaMemcpyDeviceToHost));
            d2h_timer.record_stop();
        }

        e2e_timer.record_stop();
        CUDA_CHECK(cudaDeviceSynchronize());

        const double b_ms = static_cast<double>(blur_timer.elapsed_ms());
        const double s_ms = static_cast<double>(sobel_timer.elapsed_ms());
        const double t_ms = static_cast<double>(thresh_timer.elapsed_ms());
        blur_s.push_back(b_ms);
        sobel_s.push_back(s_ms);
        thresh_s.push_back(t_ms);
        kern_s.push_back(b_ms + s_ms + t_ms);
        h2d_s.push_back(static_cast<double>(h2d_timer.elapsed_ms()));
        d2h_s.push_back(static_cast<double>(d2h_timer.elapsed_ms()));
        e2e_s.push_back(static_cast<double>(e2e_timer.elapsed_ms()));
    }

    CUDA_CHECK(cudaFree(d_thresh));
    CUDA_CHECK(cudaFree(d_edges));
    CUDA_CHECK(cudaFree(d_blur));
    CUDA_CHECK(cudaFree(d_in));

    Stage3Timing timing;
    double unused_std = 0.0;
    compute_mean_std(blur_s, timing.blur_kernel_ms, unused_std);
    compute_mean_std(sobel_s, timing.sobel_kernel_ms, unused_std);
    compute_mean_std(thresh_s, timing.thresh_kernel_ms, unused_std);
    compute_mean_std(kern_s, timing.total_kernel_ms, timing.total_kernel_std_ms);
    compute_mean_std(h2d_s, timing.h2d_ms, unused_std);
    compute_mean_std(d2h_s, timing.d2h_ms, unused_std);
    compute_mean_std(e2e_s, timing.end_to_end_ms, timing.end_to_end_std_ms);
    return timing;
}
