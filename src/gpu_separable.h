#ifndef GPU_SEPARABLE_H
#define GPU_SEPARABLE_H

#include "timing.h"

// Runs the separable 1D tiled Gaussian blur (horizontal + vertical passes with 1D halos
// and __constant__ 1D weights) followed by tiled Sobel edge detection.
// Reduces Gaussian convolution complexity from O(K^2) to O(2K) per pixel.
GpuPipelineTiming run_pipeline_separable_gpu(const unsigned char* h_in,
                                             unsigned char* h_blur_out,
                                             unsigned char* h_edges_out,
                                             int w,
                                             int h,
                                             int ksize,
                                             int block_size,
                                             int runs);

#endif // GPU_SEPARABLE_H
