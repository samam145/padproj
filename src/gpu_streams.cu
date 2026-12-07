#include "gpu_streams.h"

#include "cuda_utils.h"
#include "gpu_tiled.h"
#include "nvtx_utils.h"
#include "timing.h"

#include <cstddef>
#include <cstring>
#include <vector>

StreamBatchTiming run_pipeline_streams_gpu(const unsigned char* h_in,
                                           unsigned char* h_blur_out,
                                           unsigned char* h_edges_out,
                                           int w,
                                           int h,
                                           int ksize,
                                           int block_size,
                                           int batch_size,
                                           int num_streams,
                                           int runs) {
    const std::size_t img_bytes =
        static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * sizeof(unsigned char);
    const std::size_t batch_bytes = img_bytes * static_cast<std::size_t>(batch_size);

    upload_gaussian_const_2d(ksize);

    // 1. Pageable host buffers for sequential baseline.
    std::vector<unsigned char> pag_in(batch_bytes);
    std::vector<unsigned char> pag_blur(batch_bytes, 0);
    std::vector<unsigned char> pag_edges(batch_bytes, 0);
    for (int i = 0; i < batch_size; ++i) {
        std::memcpy(pag_in.data() + static_cast<std::size_t>(i) * img_bytes, h_in, img_bytes);
    }

    // 2. Pinned host buffers via cudaMallocHost for high-speed DMA + async overlap.
    unsigned char* pin_in = nullptr;
    unsigned char* pin_blur = nullptr;
    unsigned char* pin_edges = nullptr;
    CUDA_CHECK(cudaMallocHost(&pin_in, batch_bytes));
    CUDA_CHECK(cudaMallocHost(&pin_blur, batch_bytes));
    CUDA_CHECK(cudaMallocHost(&pin_edges, batch_bytes));
    std::memcpy(pin_in, pag_in.data(), batch_bytes);

    // 3. Per-stream device buffers and CUDA streams.
    std::vector<cudaStream_t> streams(static_cast<std::size_t>(num_streams), nullptr);
    std::vector<unsigned char*> d_in(static_cast<std::size_t>(num_streams), nullptr);
    std::vector<unsigned char*> d_blur(static_cast<std::size_t>(num_streams), nullptr);
    std::vector<unsigned char*> d_edges(static_cast<std::size_t>(num_streams), nullptr);

    for (int s = 0; s < num_streams; ++s) {
        const std::size_t su = static_cast<std::size_t>(s);
        CUDA_CHECK(cudaStreamCreate(&streams[su]));
        CUDA_CHECK(cudaMalloc(&d_in[su], img_bytes));
        CUDA_CHECK(cudaMalloc(&d_blur[su], img_bytes));
        CUDA_CHECK(cudaMalloc(&d_edges[su], img_bytes));
    }

    auto run_pageable_seq = [&]() {
        NVTX_RANGE("Batch_Pageable_1Stream");
        for (int i = 0; i < batch_size; ++i) {
            const std::size_t off = static_cast<std::size_t>(i) * img_bytes;
            CUDA_CHECK(cudaMemcpy(d_in[0], pag_in.data() + off, img_bytes, cudaMemcpyHostToDevice));
            launch_blur_tiled_stream(d_in[0], d_blur[0], w, h, ksize, block_size, 0);
            launch_sobel_tiled_stream(d_blur[0], d_edges[0], w, h, block_size, 0);
            CUDA_CHECK(cudaMemcpy(pag_blur.data() + off, d_blur[0], img_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(pag_edges.data() + off, d_edges[0], img_bytes, cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    };

    auto run_pinned_seq = [&]() {
        NVTX_RANGE("Batch_Pinned_1Stream");
        for (int i = 0; i < batch_size; ++i) {
            const std::size_t off = static_cast<std::size_t>(i) * img_bytes;
            CUDA_CHECK(cudaMemcpyAsync(d_in[0], pin_in + off, img_bytes, cudaMemcpyHostToDevice, streams[0]));
            launch_blur_tiled_stream(d_in[0], d_blur[0], w, h, ksize, block_size, streams[0]);
            launch_sobel_tiled_stream(d_blur[0], d_edges[0], w, h, block_size, streams[0]);
            CUDA_CHECK(cudaMemcpyAsync(pin_blur + off, d_blur[0], img_bytes, cudaMemcpyDeviceToHost, streams[0]));
            CUDA_CHECK(cudaMemcpyAsync(pin_edges + off, d_edges[0], img_bytes, cudaMemcpyDeviceToHost, streams[0]));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    };

    auto run_pinned_multi = [&]() {
        NVTX_RANGE("Batch_Pinned_MultiStream");
        for (int i = 0; i < batch_size; ++i) {
            const std::size_t su = static_cast<std::size_t>(i % num_streams);
            const std::size_t off = static_cast<std::size_t>(i) * img_bytes;
            CUDA_CHECK(cudaMemcpyAsync(d_in[su], pin_in + off, img_bytes, cudaMemcpyHostToDevice, streams[su]));
            launch_blur_tiled_stream(d_in[su], d_blur[su], w, h, ksize, block_size, streams[su]);
            launch_sobel_tiled_stream(d_blur[su], d_edges[su], w, h, block_size, streams[su]);
            CUDA_CHECK(cudaMemcpyAsync(pin_blur + off, d_blur[su], img_bytes, cudaMemcpyDeviceToHost, streams[su]));
            CUDA_CHECK(cudaMemcpyAsync(pin_edges + off, d_edges[su], img_bytes, cudaMemcpyDeviceToHost, streams[su]));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    };

    // 1 warm-up run of each variant (discarded).
    run_pageable_seq();
    run_pinned_seq();
    run_pinned_multi();

    // Timed runs using host wall-clock around synchronized multi-stream batch execution.
    CpuTimer timer;
    double pag_total = 0.0;
    double pin1_total = 0.0;
    double pinN_total = 0.0;

    for (int r = 0; r < runs; ++r) {
        timer.start();
        run_pageable_seq();
        pag_total += timer.stop_ms();

        timer.start();
        run_pinned_seq();
        pin1_total += timer.stop_ms();

        timer.start();
        run_pinned_multi();
        pinN_total += timer.stop_ms();
    }

    // Copy last image from pinned multi-stream output for caller verification/saving.
    const std::size_t last_off = static_cast<std::size_t>(batch_size - 1) * img_bytes;
    std::memcpy(h_blur_out, pin_blur + last_off, img_bytes);
    std::memcpy(h_edges_out, pin_edges + last_off, img_bytes);

    for (int s = 0; s < num_streams; ++s) {
        const std::size_t su = static_cast<std::size_t>(s);
        CUDA_CHECK(cudaFree(d_edges[su]));
        CUDA_CHECK(cudaFree(d_blur[su]));
        CUDA_CHECK(cudaFree(d_in[su]));
        CUDA_CHECK(cudaStreamDestroy(streams[su]));
    }
    CUDA_CHECK(cudaFreeHost(pin_edges));
    CUDA_CHECK(cudaFreeHost(pin_blur));
    CUDA_CHECK(cudaFreeHost(pin_in));

    StreamBatchTiming res;
    res.batch_size = batch_size;
    res.num_streams = num_streams;
    res.pageable_seq_ms = pag_total / static_cast<double>(runs);
    res.pinned_seq_ms = pin1_total / static_cast<double>(runs);
    res.pinned_multi_ms = pinN_total / static_cast<double>(runs);
    res.speedup_pinned_vs_pageable =
        (res.pinned_seq_ms > 0.0) ? (res.pageable_seq_ms / res.pinned_seq_ms) : 0.0;
    res.speedup_streams_vs_pageable =
        (res.pinned_multi_ms > 0.0) ? (res.pageable_seq_ms / res.pinned_multi_ms) : 0.0;
    res.speedup_streams_vs_pinned =
        (res.pinned_multi_ms > 0.0) ? (res.pinned_seq_ms / res.pinned_multi_ms) : 0.0;
    return res;
}
