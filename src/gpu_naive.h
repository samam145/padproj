#ifndef GPU_NAIVE_H
#define GPU_NAIVE_H

#include "timing.h"

// Runs the naive CUDA Gaussian blur + Sobel pipeline (1 warmup + `runs` timed iterations).
// Measures both kernel-only and end-to-end (H2D + kernels + D2H) times via cudaEvent_t.
GpuPipelineTiming run_pipeline_naive_gpu(const unsigned char* h_in,
                                         unsigned char* h_blur_out,
                                         unsigned char* h_edges_out,
                                         int w,
                                         int h,
                                         int ksize,
                                         int block_size,
                                         int runs);

#endif // GPU_NAIVE_H
