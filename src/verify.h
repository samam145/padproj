#ifndef VERIFY_H
#define VERIFY_H

#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <string>

struct VerifyResult {
    int max_abs_diff = 0;
    std::size_t mismatch_count = 0; // pixels with |gpu - cpu| > 0
    std::size_t error_count = 0;    // pixels with |gpu - cpu| > 1
    std::size_t total_pixels = 0;

    bool passed() const {
        return max_abs_diff <= 1 && error_count == 0;
    }
};

inline VerifyResult compare_images(const unsigned char* cpu_ref,
                                   const unsigned char* gpu_out,
                                   std::size_t count) {
    VerifyResult res;
    res.total_pixels = count;

    for (std::size_t i = 0; i < count; ++i) {
        const int diff = std::abs(static_cast<int>(gpu_out[i]) -
                                  static_cast<int>(cpu_ref[i]));
        if (diff > res.max_abs_diff) {
            res.max_abs_diff = diff;
        }
        if (diff > 0) {
            ++res.mismatch_count;
        }
        if (diff > 1) {
            ++res.error_count;
        }
    }

    return res;
}

inline void print_verify_result(const std::string& stage_name,
                                const VerifyResult& res) {
    std::cout << "Verify [" << stage_name << "]: "
              << (res.passed() ? "PASS" : "FAIL")
              << " | max_diff=" << res.max_abs_diff
              << " | mismatches(diff>0)=" << res.mismatch_count
              << " | errors(diff>1)=" << res.error_count
              << " / " << res.total_pixels << "\n";
}

#endif // VERIFY_H
