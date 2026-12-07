#include "gpu_tiled.h"

#include "cpu_ref.h"
#include "cuda_utils.h"
#include "nvtx_utils.h"
#include "timing.h"

#include <cstddef>
#include <iomanip>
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
 * Kernel: blur_tiled_global<BX, BY>
 * Thread mapping: Identical to blur_tiled<BX, BY>.
 * Tile size:      (BY + 2*R) x (BX + 2*R) where R = ksize / 2 (R in {1, 2, 3}).
 * Halo loading:   Identical cooperative strided halo load with clamp-to-edge.
 * Memory used:    Reads input pixels from dynamic shared memory, but reads Gaussian filter
 *                 weights (`kernel`) from global memory to isolate the speedup of shared-memory
 *                 tiling from __constant__ memory caching (Experiment 4 ablation).
 * Sync points:    One __syncthreads() after cooperative tile load; bounds check after barrier.
 * Shared memory:  Dynamic shared memory = (BX + 2*R) * (BY + 2*R) * sizeof(unsigned char) bytes.
 */
template <int BX, int BY>
__global__ void blur_tiled_global(const unsigned char* __restrict__ in,
                                  unsigned char* __restrict__ out,
                                  const float* __restrict__ kernel,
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
            acc += pixel * kernel[krow + (dx + radius)];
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
                       int ksize,
                       cudaStream_t stream = 0) {
    const int radius = ksize / 2;
    const dim3 block(BX, BY);
    const dim3 grid(static_cast<unsigned int>((w + BX - 1) / BX),
                    static_cast<unsigned int>((h + BY - 1) / BY));
    const std::size_t smem_bytes =
        static_cast<std::size_t>(BX + 2 * radius) *
        static_cast<std::size_t>(BY + 2 * radius) *
        sizeof(unsigned char);

    blur_tiled<BX, BY><<<grid, block, smem_bytes, stream>>>(d_in, d_out, w, h, ksize);
    CUDA_CHECK_LAST();
}

template <int BX, int BY>
void launch_blur_tiled_global(const unsigned char* d_in,
                              unsigned char* d_out,
                              const float* d_kernel,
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

    blur_tiled_global<BX, BY><<<grid, block, smem_bytes>>>(d_in, d_out, d_kernel, w, h, ksize);
    CUDA_CHECK_LAST();
}

template <int BX, int BY>
void launch_sobel_tiled(const unsigned char* d_in,
                        unsigned char* d_out,
                        int w,
                        int h,
                        cudaStream_t stream = 0) {
    const dim3 block(BX, BY);
    const dim3 grid(static_cast<unsigned int>((w + BX - 1) / BX),
                    static_cast<unsigned int>((h + BY - 1) / BY));
    const std::size_t smem_bytes =
        static_cast<std::size_t>(BX + 2) *
        static_cast<std::size_t>(BY + 2) *
        sizeof(unsigned char);

    sobel_tiled<BX, BY><<<grid, block, smem_bytes, stream>>>(d_in, d_out, w, h);
    CUDA_CHECK_LAST();
}

void dispatch_blur_tiled(const unsigned char* d_in,
                         unsigned char* d_out,
                         int w,
                         int h,
                         int ksize,
                         int block_size,
                         cudaStream_t stream = 0) {
    switch (block_size) {
        case 8:  launch_blur_tiled<8, 8>(d_in, d_out, w, h, ksize, stream); break;
        case 16: launch_blur_tiled<16, 16>(d_in, d_out, w, h, ksize, stream); break;
        case 32: launch_blur_tiled<32, 32>(d_in, d_out, w, h, ksize, stream); break;
        default:
            throw std::invalid_argument(
                "Unsupported tiled block size (expected 8, 16, or 32): " +
                std::to_string(block_size));
    }
}

void dispatch_blur_tiled_global(const unsigned char* d_in,
                                unsigned char* d_out,
                                const float* d_kernel,
                                int w,
                                int h,
                                int ksize,
                                int block_size) {
    switch (block_size) {
        case 8:  launch_blur_tiled_global<8, 8>(d_in, d_out, d_kernel, w, h, ksize); break;
        case 16: launch_blur_tiled_global<16, 16>(d_in, d_out, d_kernel, w, h, ksize); break;
        case 32: launch_blur_tiled_global<32, 32>(d_in, d_out, d_kernel, w, h, ksize); break;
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
                          int block_size,
                          cudaStream_t stream = 0) {
    switch (block_size) {
        case 8:  launch_sobel_tiled<8, 8>(d_in, d_out, w, h, stream); break;
        case 16: launch_sobel_tiled<16, 16>(d_in, d_out, w, h, stream); break;
        case 32: launch_sobel_tiled<32, 32>(d_in, d_out, w, h, stream); break;
        default:
            throw std::invalid_argument(
                "Unsupported tiled block size (expected 8, 16, or 32): " +
                std::to_string(block_size));
    }
}

GpuPipelineTiming run_pipeline_tiled_impl(const unsigned char* h_in,
                                          unsigned char* h_blur_out,
                                          unsigned char* h_edges_out,
                                          int w,
                                          int h,
                                          int ksize,
                                          int block_size,
                                          int runs,
                                          bool use_constant_mem) {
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

    if (use_constant_mem) {
        // Upload Gaussian weights to constant memory once per ksize.
        NVTX_RANGE("Tiled_ConstUpload");
        CUDA_CHECK(cudaMemcpyToSymbol(c_kernel, h_kernel.data(), kernel_bytes));
    } else {
        CUDA_CHECK(cudaMalloc(&d_kernel, kernel_bytes));
    }

    // 1 warm-up run (discarded from timing).
    {
        NVTX_RANGE("Tiled_Warmup");
        CUDA_CHECK(cudaMemcpy(d_in, h_in, img_bytes, cudaMemcpyHostToDevice));
        if (use_constant_mem) {
            dispatch_blur_tiled(d_in, d_blur, w, h, ksize, block_size);
        } else {
            CUDA_CHECK(cudaMemcpy(d_kernel, h_kernel.data(), kernel_bytes, cudaMemcpyHostToDevice));
            dispatch_blur_tiled_global(d_in, d_blur, d_kernel, w, h, ksize, block_size);
        }
        dispatch_sobel_tiled(d_blur, d_edges, w, h, block_size);
        CUDA_CHECK(cudaMemcpy(h_blur_out, d_blur, img_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_edges_out, d_edges, img_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Timed runs (no file I/O inside timed regions).
    GpuEventTimer e2e_timer;
    GpuEventTimer h2d_timer;
    GpuEventTimer blur_timer;
    GpuEventTimer sobel_timer;
    GpuEventTimer d2h_timer;

    std::vector<double> blur_samples;
    std::vector<double> sobel_samples;
    std::vector<double> kernel_samples;
    std::vector<double> h2d_samples;
    std::vector<double> d2h_samples;
    std::vector<double> e2e_samples;
    blur_samples.reserve(static_cast<std::size_t>(runs));
    sobel_samples.reserve(static_cast<std::size_t>(runs));
    kernel_samples.reserve(static_cast<std::size_t>(runs));
    h2d_samples.reserve(static_cast<std::size_t>(runs));
    d2h_samples.reserve(static_cast<std::size_t>(runs));
    e2e_samples.reserve(static_cast<std::size_t>(runs));

    for (int r = 0; r < runs; ++r) {
        NVTX_RANGE(use_constant_mem ? "Tiled_TimedRun" : "TiledGlobal_TimedRun");
        e2e_timer.record_start();

        {
            NVTX_RANGE("Tiled_H2D");
            h2d_timer.record_start();
            CUDA_CHECK(cudaMemcpy(d_in, h_in, img_bytes, cudaMemcpyHostToDevice));
            if (!use_constant_mem) {
                CUDA_CHECK(cudaMemcpy(d_kernel, h_kernel.data(), kernel_bytes, cudaMemcpyHostToDevice));
            }
            h2d_timer.record_stop();
        }

        {
            NVTX_RANGE(use_constant_mem ? "Tiled_BlurKernel" : "TiledGlobal_BlurKernel");
            blur_timer.record_start();
            if (use_constant_mem) {
                dispatch_blur_tiled(d_in, d_blur, w, h, ksize, block_size);
            } else {
                dispatch_blur_tiled_global(d_in, d_blur, d_kernel, w, h, ksize, block_size);
            }
            blur_timer.record_stop();
        }

        {
            NVTX_RANGE("Tiled_SobelKernel");
            sobel_timer.record_start();
            dispatch_sobel_tiled(d_blur, d_edges, w, h, block_size);
            sobel_timer.record_stop();
        }

        {
            NVTX_RANGE("Tiled_D2H");
            d2h_timer.record_start();
            CUDA_CHECK(cudaMemcpy(h_blur_out, d_blur, img_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_edges_out, d_edges, img_bytes, cudaMemcpyDeviceToHost));
            d2h_timer.record_stop();
        }

        e2e_timer.record_stop();
        CUDA_CHECK(cudaDeviceSynchronize());

        const double b_ms = static_cast<double>(blur_timer.elapsed_ms());
        const double s_ms = static_cast<double>(sobel_timer.elapsed_ms());
        blur_samples.push_back(b_ms);
        sobel_samples.push_back(s_ms);
        kernel_samples.push_back(b_ms + s_ms);
        h2d_samples.push_back(static_cast<double>(h2d_timer.elapsed_ms()));
        d2h_samples.push_back(static_cast<double>(d2h_timer.elapsed_ms()));
        e2e_samples.push_back(static_cast<double>(e2e_timer.elapsed_ms()));
    }

    if (d_kernel != nullptr) {
        CUDA_CHECK(cudaFree(d_kernel));
    }
    CUDA_CHECK(cudaFree(d_edges));
    CUDA_CHECK(cudaFree(d_blur));
    CUDA_CHECK(cudaFree(d_in));

    GpuPipelineTiming timing;
    double unused_std = 0.0;
    compute_mean_std(blur_samples, timing.blur_kernel_ms, unused_std);
    compute_mean_std(sobel_samples, timing.sobel_kernel_ms, unused_std);
    compute_mean_std(kernel_samples, timing.total_kernel_ms, timing.total_kernel_std_ms);
    compute_mean_std(h2d_samples, timing.h2d_ms, unused_std);
    compute_mean_std(d2h_samples, timing.d2h_ms, unused_std);
    compute_mean_std(e2e_samples, timing.end_to_end_ms, timing.end_to_end_std_ms);
    return timing;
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
    return run_pipeline_tiled_impl(h_in, h_blur_out, h_edges_out, w, h, ksize, block_size, runs, true);
}

GpuPipelineTiming run_pipeline_tiled_global_gpu(const unsigned char* h_in,
                                                unsigned char* h_blur_out,
                                                unsigned char* h_edges_out,
                                                int w,
                                                int h,
                                                int ksize,
                                                int block_size,
                                                int runs) {
    return run_pipeline_tiled_impl(h_in, h_blur_out, h_edges_out, w, h, ksize, block_size, runs, false);
}

namespace {

template <int BX, int BY>
void report_tiled_occ_for_block(std::ostream& os, const cudaDeviceProp& prop) {
    const int threads = BX * BY;
    const std::string bstr = std::to_string(BX) + "x" + std::to_string(BY);

    for (int ksize : {3, 5, 7}) {
        const int radius = ksize / 2;
        const std::size_t smem =
            static_cast<std::size_t>(BX + 2 * radius) *
            static_cast<std::size_t>(BY + 2 * radius) *
            sizeof(unsigned char);
        int blocks = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, blur_tiled<BX, BY>, threads, smem));
        const double occ =
            100.0 * static_cast<double>(blocks * threads) /
            static_cast<double>(prop.maxThreadsPerMultiProcessor);

        os << std::left << std::setw(22) << ("blur_tiled(k=" + std::to_string(ksize) + ")")
           << std::setw(8) << bstr
           << std::setw(10) << smem
           << std::setw(12) << blocks
           << std::setw(12) << ((blocks * threads) / prop.warpSize)
           << std::fixed << std::setprecision(1) << occ << "\n";
    }

    const std::size_t sobel_smem =
        static_cast<std::size_t>(BX + 2) *
        static_cast<std::size_t>(BY + 2) *
        sizeof(unsigned char);
    int sobel_blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &sobel_blocks, sobel_tiled<BX, BY>, threads, sobel_smem));
    const double sobel_occ =
        100.0 * static_cast<double>(sobel_blocks * threads) /
        static_cast<double>(prop.maxThreadsPerMultiProcessor);

    os << std::left << std::setw(22) << "sobel_tiled"
       << std::setw(8) << bstr
       << std::setw(10) << sobel_smem
       << std::setw(12) << sobel_blocks
       << std::setw(12) << ((sobel_blocks * threads) / prop.warpSize)
       << std::fixed << std::setprecision(1) << sobel_occ << "\n";
}

} // namespace

void print_occupancy_report_tiled(std::ostream& os) {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    os << "\n--- Tiled Kernels Theoretical Occupancy ---\n";
    os << std::left << std::setw(22) << "Kernel"
       << std::setw(8) << "Block"
       << std::setw(10) << "Smem(B)"
       << std::setw(12) << "Blocks/SM"
       << std::setw(12) << "Warps/SM"
       << "Occupancy(%)\n";

    report_tiled_occ_for_block<8, 8>(os, prop);
    report_tiled_occ_for_block<16, 16>(os, prop);
    report_tiled_occ_for_block<32, 32>(os, prop);
}

void upload_gaussian_const_2d(int ksize) {
    const std::vector<float> h_kernel = build_gaussian_kernel(ksize);
    CUDA_CHECK(cudaMemcpyToSymbol(c_kernel, h_kernel.data(), h_kernel.size() * sizeof(float)));
}

void launch_blur_tiled_stream(const unsigned char* d_in,
                              unsigned char* d_out,
                              int w,
                              int h,
                              int ksize,
                              int block_size,
                              cudaStream_t stream) {
    dispatch_blur_tiled(d_in, d_out, w, h, ksize, block_size, stream);
}

void launch_sobel_tiled_stream(const unsigned char* d_in,
                               unsigned char* d_out,
                               int w,
                               int h,
                               int block_size,
                               cudaStream_t stream) {
    dispatch_sobel_tiled(d_in, d_out, w, h, block_size, stream);
}
