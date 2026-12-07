#ifndef GPU_STREAMS_H
#define GPU_STREAMS_H

struct StreamBatchTiming {
    int batch_size = 16;
    int num_streams = 3;
    double pageable_seq_ms = 0.0; // Total batch time using pageable host memory, 1 stream
    double pinned_seq_ms = 0.0;   // Total batch time using cudaMallocHost, 1 stream
    double pinned_multi_ms = 0.0; // Total batch time using cudaMallocHost, N streams overlapped
    double speedup_pinned_vs_pageable = 0.0;
    double speedup_streams_vs_pageable = 0.0;
    double speedup_streams_vs_pinned = 0.0;
};

// Benchmarks a batch of `batch_size` images (default 16) comparing:
//   1. Pageable host memory + default stream (sequential)
//   2. Pinned host memory (cudaMallocHost) + 1 stream (sequential)
//   3. Pinned host memory (cudaMallocHost) + `num_streams` CUDA streams (overlapped H2D/kernel/D2H)
// Writes the last batch image's blur and edges into `h_blur_out` and `h_edges_out` for verification.
StreamBatchTiming run_pipeline_streams_gpu(const unsigned char* h_in,
                                           unsigned char* h_blur_out,
                                           unsigned char* h_edges_out,
                                           int w,
                                           int h,
                                           int ksize,
                                           int block_size,
                                           int batch_size,
                                           int num_streams,
                                           int runs);

#endif // GPU_STREAMS_H
