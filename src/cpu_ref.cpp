#include "cpu_ref.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace {

// Clamp-to-edge border policy used across all CPU and GPU stages.
inline int clamp_coord(int v, int lo, int hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

// Round float accumulator and clamp to [0, 255] before casting to unsigned char.
inline unsigned char float_to_u8(float v) {
    float r = std::round(v);
    if (r < 0.0f) r = 0.0f;
    if (r > 255.0f) r = 255.0f;
    return static_cast<unsigned char>(r);
}

} // namespace

float gaussian_sigma_for_size(int ksize) {
    switch (ksize) {
        case 3: return 0.8f;
        case 5: return 1.0f;
        case 7: return 1.4f;
        default:
            throw std::invalid_argument(
                "Unsupported Gaussian kernel size (expected 3, 5, or 7): " +
                std::to_string(ksize));
    }
}

std::vector<float> build_gaussian_kernel(int ksize) {
    const float sigma = gaussian_sigma_for_size(ksize);
    const int radius = ksize / 2;
    const float two_sigma_sq = 2.0f * sigma * sigma;

    std::vector<float> kernel(static_cast<std::size_t>(ksize * ksize), 0.0f);
    float sum = 0.0f;

    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            const float dist_sq = static_cast<float>(dx * dx + dy * dy);
            const float weight = std::exp(-dist_sq / two_sigma_sq);
            kernel[static_cast<std::size_t>((dy + radius) * ksize + (dx + radius))] = weight;
            sum += weight;
        }
    }

    for (float& w : kernel) {
        w /= sum;
    }

    return kernel;
}

std::vector<float> build_gaussian_kernel_1d(int ksize) {
    const float sigma = gaussian_sigma_for_size(ksize);
    const int radius = ksize / 2;
    const float two_sigma_sq = 2.0f * sigma * sigma;

    std::vector<float> kernel(static_cast<std::size_t>(ksize), 0.0f);
    float sum = 0.0f;

    for (int d = -radius; d <= radius; ++d) {
        const float dist_sq = static_cast<float>(d * d);
        const float weight = std::exp(-dist_sq / two_sigma_sq);
        kernel[static_cast<std::size_t>(d + radius)] = weight;
        sum += weight;
    }

    for (float& w : kernel) {
        w /= sum;
    }

    return kernel;
}

void gaussian_blur_cpu(const unsigned char* in,
                       unsigned char* out,
                       int w,
                       int h,
                       int ksize) {
    const std::vector<float> kernel = build_gaussian_kernel(ksize);
    const int radius = ksize / 2;

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int dy = -radius; dy <= radius; ++dy) {
                const int sy = clamp_coord(y + dy, 0, h - 1);
                const int krow = (dy + radius) * ksize;
                for (int dx = -radius; dx <= radius; ++dx) {
                    const int sx = clamp_coord(x + dx, 0, w - 1);
                    const float pixel = static_cast<float>(in[sy * w + sx]);
                    acc += pixel * kernel[static_cast<std::size_t>(krow + (dx + radius))];
                }
            }
            out[y * w + x] = float_to_u8(acc);
        }
    }
}

void gaussian_blur_separable_cpu(const unsigned char* in,
                                 unsigned char* out,
                                 int w,
                                 int h,
                                 int ksize) {
    const std::vector<float> kernel = build_gaussian_kernel_1d(ksize);
    const int radius = ksize / 2;
    const std::size_t n =
        static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    std::vector<float> temp(n, 0.0f);

    // Horizontal pass: unsigned char -> float intermediate (clamp-to-edge on X).
    for (int y = 0; y < h; ++y) {
        const int row = y * w;
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int dx = -radius; dx <= radius; ++dx) {
                const int sx = clamp_coord(x + dx, 0, w - 1);
                acc += static_cast<float>(in[row + sx]) *
                       kernel[static_cast<std::size_t>(dx + radius)];
            }
            temp[static_cast<std::size_t>(row + x)] = acc;
        }
    }

    // Vertical pass: float intermediate -> rounded/clamped unsigned char (clamp-to-edge on Y).
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int dy = -radius; dy <= radius; ++dy) {
                const int sy = clamp_coord(y + dy, 0, h - 1);
                acc += temp[static_cast<std::size_t>(sy * w + x)] *
                       kernel[static_cast<std::size_t>(dy + radius)];
            }
            out[y * w + x] = float_to_u8(acc);
        }
    }
}

void sobel_cpu(const unsigned char* in,
               unsigned char* out,
               int w,
               int h) {
    static const float kGx[3][3] = {
        {-1.0f, 0.0f, 1.0f},
        {-2.0f, 0.0f, 2.0f},
        {-1.0f, 0.0f, 1.0f}
    };
    static const float kGy[3][3] = {
        {-1.0f, -2.0f, -1.0f},
        { 0.0f,  0.0f,  0.0f},
        { 1.0f,  2.0f,  1.0f}
    };

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float gx = 0.0f;
            float gy = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                const int sy = clamp_coord(y + dy, 0, h - 1);
                for (int dx = -1; dx <= 1; ++dx) {
                    const int sx = clamp_coord(x + dx, 0, w - 1);
                    const float pixel = static_cast<float>(in[sy * w + sx]);
                    gx += pixel * kGx[dy + 1][dx + 1];
                    gy += pixel * kGy[dy + 1][dx + 1];
                }
            }
            const float mag = std::sqrt(gx * gx + gy * gy);
            out[y * w + x] = float_to_u8(mag);
        }
    }
}

void threshold_cpu(const unsigned char* in,
                   unsigned char* out,
                   int w,
                   int h,
                   unsigned char thresh) {
    const std::size_t n =
        static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = (in[i] >= thresh) ? 255 : 0;
    }
}
