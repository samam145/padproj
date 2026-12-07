#ifndef GPU_TILED_H
#define GPU_TILED_H

#include "timing.h"

#include <ostream>

// Runs the shared-memory tiled + constant-memory CUDA Gaussian blur + Sobel pipeline
// (1 warmup + `runs` timed iterations). Supports ksize in {3, 5, 7} and block_size in {8, 16, 32}.
// Measures both kernel-only and end-to-end (H2D + kernels + D2H) times via cudaEvent_t.
GpuPipelineTiming run_pipeline_tiled_gpu(const unsigned char* h_in,
                                         unsigned char* h_blur_out,
                                         unsigned char* h_edges_out,
                                         int w,
                                         int h,
                                         int ksize,
                                         int block_size,
                                         int runs);

// Ablation variant for Experiment 4: shared-memory tiling for image pixels,
// but reads Gaussian filter coefficients from global memory instead of __constant__ memory.
GpuPipelineTiming run_pipeline_tiled_global_gpu(const unsigned char* h_in,
                                                unsigned char* h_blur_out,
                                                unsigned char* h_edges_out,
                                                int w,
                                                int h,
                                                int ksize,
                                                int block_size,
                                                int runs);

// Prints theoretical occupancy (via cudaOccupancyMaxActiveBlocksPerMultiprocessor)
// for blur_tiled and sobel_tiled across block sizes 8, 16, 32 and ksize 3, 5, 7.
void print_occupancy_report_tiled(std::ostream& os);

#if defined(__CUDACC__) || defined(USE_CUDA)
// Stream-aware helpers reused by Stage 3, Separable, and Multi-Stream extensions.
void upload_gaussian_const_2d(int ksize);
void launch_blur_tiled_stream(const unsigned char* d_in,
                              unsigned char* d_out,
                              int w,
                              int h,
                              int ksize,
                              int block_size,
                              cudaStream_t stream = 0);
void launch_sobel_tiled_stream(const unsigned char* d_in,
                               unsigned char* d_out,
                               int w,
                               int h,
                               int block_size,
                               cudaStream_t stream = 0);
#endif

#endif // GPU_TILED_H
