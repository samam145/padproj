#ifndef TIMING_H
#define TIMING_H

#include "cuda_utils.h"

#include <chrono>
#include <cmath>
#include <vector>

struct GpuPipelineTiming {
    double blur_kernel_ms = 0.0;
    double sobel_kernel_ms = 0.0;
    double total_kernel_ms = 0.0;
    double total_kernel_std_ms = 0.0;
    double h2d_ms = 0.0;
    double d2h_ms = 0.0;
    double end_to_end_ms = 0.0; // H2D + blur kernel + sobel kernel + D2H
    double end_to_end_std_ms = 0.0;
};

inline void compute_mean_std(const std::vector<double>& samples,
                             double& mean_out,
                             double& std_out) {
    if (samples.empty()) {
        mean_out = 0.0;
        std_out = 0.0;
        return;
    }
    double sum = 0.0;
    for (double v : samples) {
        sum += v;
    }
    mean_out = sum / static_cast<double>(samples.size());

    if (samples.size() < 2) {
        std_out = 0.0;
        return;
    }
    double sq_diff = 0.0;
    for (double v : samples) {
        const double d = v - mean_out;
        sq_diff += d * d;
    }
    std_out = std::sqrt(sq_diff / static_cast<double>(samples.size() - 1));
}

class CpuTimer {
public:
    void start() {
        start_ = std::chrono::high_resolution_clock::now();
    }

    // Returns elapsed time in milliseconds.
    double stop_ms() const {
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> diff = end - start_;
        return diff.count();
    }

private:
    std::chrono::high_resolution_clock::time_point start_{};
};

#if defined(__CUDACC__) || defined(USE_CUDA)
class GpuEventTimer {
public:
    GpuEventTimer() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }

    ~GpuEventTimer() {
        if (start_ != nullptr) {
            cudaEventDestroy(start_);
        }
        if (stop_ != nullptr) {
            cudaEventDestroy(stop_);
        }
    }

    GpuEventTimer(const GpuEventTimer&) = delete;
    GpuEventTimer& operator=(const GpuEventTimer&) = delete;

    void record_start(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaEventRecord(start_, stream));
    }

    void record_stop(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaEventRecord(stop_, stream));
    }

    // Call after synchronizing the stream/device to retrieve elapsed milliseconds.
    float elapsed_ms() const {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }

private:
    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_ = nullptr;
};
#endif

#endif // TIMING_H
