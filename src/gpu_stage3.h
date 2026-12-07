#ifndef GPU_STAGE3_H
#define GPU_STAGE3_H

#include "timing.h"

struct Stage3Timing {
    double blur_kernel_ms = 0.0;
    double sobel_kernel_ms = 0.0;
    double thresh_kernel_ms = 0.0;
    double total_kernel_ms = 0.0;
    double total_kernel_std_ms = 0.0;
    double h2d_ms = 0.0;
    double d2h_ms = 0.0;
    double end_to_end_ms = 0.0;
    double end_to_end_std_ms = 0.0;
};

// Runs the 3-stage tiled GPU pipeline: Gaussian blur -> Sobel -> Binary Threshold.
// 1 warm-up run (discarded) + `runs` timed runs using cudaEvent_t.
Stage3Timing run_pipeline_stage3_gpu(const unsigned char* h_in,
                                     unsigned char* h_blur_out,
                                     unsigned char* h_edges_out,
                                     unsigned char* h_thresh_out,
                                     int w,
                                     int h,
                                     int ksize,
                                     int block_size,
                                     unsigned char thresh,
                                     int runs);

#endif // GPU_STAGE3_H
