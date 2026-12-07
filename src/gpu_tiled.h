#ifndef GPU_TILED_H
#define GPU_TILED_H

#include "timing.h"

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

#endif // GPU_TILED_H
