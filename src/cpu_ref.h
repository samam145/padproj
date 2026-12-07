#ifndef CPU_REF_H
#define CPU_REF_H

#include <vector>

// Returns sigma for supported Gaussian kernel sizes (3 -> 0.8, 5 -> 1.0, 7 -> 1.4).
float gaussian_sigma_for_size(int ksize);

// Builds a normalized 2D Gaussian kernel (ksize x ksize, row-major) summing to 1.0f.
std::vector<float> build_gaussian_kernel(int ksize);

// CPU reference 2D Gaussian blur (ksize in {3, 5, 7}, clamp-to-edge, float accumulation).
void gaussian_blur_cpu(const unsigned char* in,
                       unsigned char* out,
                       int w,
                       int h,
                       int ksize);

// CPU reference 3x3 Sobel edge magnitude (clamp-to-edge, float accumulation, sqrt(Gx^2+Gy^2)).
void sobel_cpu(const unsigned char* in,
               unsigned char* out,
               int w,
               int h);

#endif // CPU_REF_H
