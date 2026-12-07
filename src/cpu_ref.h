#ifndef CPU_REF_H
#define CPU_REF_H

#include <vector>

// Returns sigma for supported Gaussian kernel sizes (3 -> 0.8, 5 -> 1.0, 7 -> 1.4).
float gaussian_sigma_for_size(int ksize);

// Builds a normalized 2D Gaussian kernel (ksize x ksize, row-major) summing to 1.0f.
std::vector<float> build_gaussian_kernel(int ksize);

// Builds a normalized 1D Gaussian kernel (length ksize) summing to 1.0f for separable blur.
std::vector<float> build_gaussian_kernel_1d(int ksize);

// CPU reference 2D Gaussian blur (ksize in {3, 5, 7}, clamp-to-edge, float accumulation).
void gaussian_blur_cpu(const unsigned char* in,
                       unsigned char* out,
                       int w,
                       int h,
                       int ksize);

// CPU reference separable 1D Gaussian blur (horizontal uchar->float, then vertical float->uchar)
// matching the exact pass and accumulation order of gpu_separable.cu.
void gaussian_blur_separable_cpu(const unsigned char* in,
                                 unsigned char* out,
                                 int w,
                                 int h,
                                 int ksize);

// CPU reference 3x3 Sobel edge magnitude (clamp-to-edge, float accumulation, sqrt(Gx^2+Gy^2)).
void sobel_cpu(const unsigned char* in,
               unsigned char* out,
               int w,
               int h);

// CPU reference Stage 3 binary threshold: out[i] = (in[i] >= thresh) ? 255 : 0.
void threshold_cpu(const unsigned char* in,
                   unsigned char* out,
                   int w,
                   int h,
                   unsigned char thresh);

#endif // CPU_REF_H
