#include "cpu_ref.h"
#include "cuda_utils.h"
#include "io_pgm.h"
#include "timing.h"
#include "verify.h"

#ifndef CPU_ONLY
#include "gpu_naive.h"
#include "gpu_tiled.h"
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog
        << " --in <input.pgm> [--ksize 3|5|7] [--mode cpu|naive|tiled] "
           "[--block 8|16|32] [--out-prefix <prefix>] [--runs <N>] "
           "[--verify] [--debug]\n"
        << "Options:\n"
        << "  --in <path>          Input 8-bit binary PGM (P5) file (required)\n"
        << "  --ksize <3|5|7>      Gaussian kernel size (default: 5)\n"
        << "  --mode <cpu|naive|tiled> Execution mode (default: cpu)\n"
        << "  --block <8|16|32>    CUDA thread block dimension (BxB, default: 16)\n"
        << "  --out-prefix <path>  Output prefix for *_blur.pgm and *_edges.pgm "
           "(default: images/out/out)\n"
        << "  --runs <N>           Number of timed runs after 1 warm-up (default: 10)\n"
        << "  --verify             Compare GPU output against CPU reference\n"
        << "  --debug              Print pixel matrices and kernel weights for hand inspection\n"
        << "  --help, -h           Show this help message\n";
}

void print_matrix_u8(const std::string& title,
                     const std::vector<unsigned char>& buf,
                     int w,
                     int h) {
    const int max_dim = 16;
    const int show_h = (h < max_dim) ? h : max_dim;
    const int show_w = (w < max_dim) ? w : max_dim;

    std::cout << "\n=== " << title << " (" << w << "x" << h;
    if (w > max_dim || h > max_dim) {
        std::cout << ", showing top-left " << show_w << "x" << show_h;
    }
    std::cout << ") ===\n";

    std::cout << "    ";
    for (int x = 0; x < show_w; ++x) {
        std::cout << std::setw(4) << x;
    }
    std::cout << "\n";

    for (int y = 0; y < show_h; ++y) {
        std::cout << std::setw(2) << y << ": ";
        for (int x = 0; x < show_w; ++x) {
            std::cout << std::setw(4)
                      << static_cast<int>(buf[static_cast<std::size_t>(y * w + x)]);
        }
        std::cout << "\n";
    }
}

void print_gaussian_kernel(int ksize) {
    const std::vector<float> kernel = build_gaussian_kernel(ksize);
    const float sigma = gaussian_sigma_for_size(ksize);
    float sum = 0.0f;

    std::cout << "\n=== Gaussian Kernel (" << ksize << "x" << ksize
              << ", sigma=" << std::fixed << std::setprecision(2) << sigma << ") ===\n";
    std::cout << std::fixed << std::setprecision(6);
    for (int y = 0; y < ksize; ++y) {
        for (int x = 0; x < ksize; ++x) {
            const float val = kernel[static_cast<std::size_t>(y * ksize + x)];
            sum += val;
            std::cout << std::setw(10) << val;
        }
        std::cout << "\n";
    }
    std::cout << "Kernel sum = " << std::setprecision(7) << sum << "\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string in_path;
    std::string mode = "cpu";
    std::string out_prefix = "images/out/out";
    int ksize = 5;
    int block_size = 16;
    int runs = 10;
    bool verify = false;
    bool debug = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--in" && i + 1 < argc) {
            in_path = argv[++i];
        } else if (arg == "--ksize" && i + 1 < argc) {
            ksize = std::atoi(argv[++i]);
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (arg == "--block" && i + 1 < argc) {
            block_size = std::atoi(argv[++i]);
        } else if (arg == "--out-prefix" && i + 1 < argc) {
            out_prefix = argv[++i];
        } else if (arg == "--runs" && i + 1 < argc) {
            runs = std::atoi(argv[++i]);
        } else if (arg == "--verify") {
            verify = true;
        } else if (arg == "--debug") {
            debug = true;
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (in_path.empty()) {
        std::cerr << "Error: --in <input.pgm> is required.\n";
        print_usage(argv[0]);
        return 1;
    }

    if (ksize != 3 && ksize != 5 && ksize != 7) {
        std::cerr << "Error: --ksize must be 3, 5, or 7 (got " << ksize << ").\n";
        return 1;
    }

    if (block_size != 8 && block_size != 16 && block_size != 32) {
        std::cerr << "Error: --block must be 8, 16, or 32 (got " << block_size << ").\n";
        return 1;
    }

    if (runs < 1) {
        std::cerr << "Error: --runs must be >= 1 (got " << runs << ").\n";
        return 1;
    }

    if (mode != "cpu" && mode != "naive" && mode != "tiled") {
        std::cerr << "Error: mode '" << mode
                  << "' is not implemented (supported: cpu, naive, tiled).\n";
        return 1;
    }

    int exit_code = 0;

    try {
        const ImagePGM img = read_pgm(in_path);
        const std::size_t n =
            static_cast<std::size_t>(img.width) * static_cast<std::size_t>(img.height);
        std::vector<unsigned char> blurred(n, 0);
        std::vector<unsigned char> edges(n, 0);

        if (mode == "cpu") {
            // 1 warm-up run (discarded from timing).
            gaussian_blur_cpu(img.data.data(), blurred.data(), img.width, img.height, ksize);
            sobel_cpu(blurred.data(), edges.data(), img.width, img.height);

            // Timed runs (no file I/O inside timed regions).
            CpuTimer timer;
            double blur_total_ms = 0.0;
            double sobel_total_ms = 0.0;

            for (int r = 0; r < runs; ++r) {
                timer.start();
                gaussian_blur_cpu(img.data.data(), blurred.data(), img.width, img.height, ksize);
                blur_total_ms += timer.stop_ms();

                timer.start();
                sobel_cpu(blurred.data(), edges.data(), img.width, img.height);
                sobel_total_ms += timer.stop_ms();
            }

            const double blur_avg_ms = blur_total_ms / static_cast<double>(runs);
            const double sobel_avg_ms = sobel_total_ms / static_cast<double>(runs);
            const double total_avg_ms = blur_avg_ms + sobel_avg_ms;

            std::cout << "Input:  " << in_path << " (" << img.width << "x" << img.height << ")\n"
                      << "Mode:   " << mode << " | ksize=" << ksize << " | runs=" << runs
                      << " (+1 warmup)\n"
                      << std::fixed << std::setprecision(3)
                      << "Timing (CPU): blur=" << blur_avg_ms << " ms, sobel=" << sobel_avg_ms
                      << " ms, total=" << total_avg_ms << " ms\n";

            if (verify) {
                std::cout << "Verify: CPU mode is the reference implementation.\n";
            }
        } else if (mode == "naive" || mode == "tiled") {
#ifdef CPU_ONLY
            std::cerr << "Error: binary was compiled with CPU_ONLY; rebuild with nvcc "
                         "(`make`) to run --mode " << mode << ".\n";
            return 1;
#else
            const GpuPipelineTiming timing =
                (mode == "naive")
                    ? run_pipeline_naive_gpu(
                          img.data.data(), blurred.data(), edges.data(),
                          img.width, img.height, ksize, block_size, runs)
                    : run_pipeline_tiled_gpu(
                          img.data.data(), blurred.data(), edges.data(),
                          img.width, img.height, ksize, block_size, runs);

            std::cout << "Input:  " << in_path << " (" << img.width << "x" << img.height << ")\n"
                      << "Mode:   " << mode << " | ksize=" << ksize
                      << " | block=" << block_size << "x" << block_size
                      << " | runs=" << runs << " (+1 warmup)\n"
                      << std::fixed << std::setprecision(3)
                      << "Timing (GPU kernel): blur=" << timing.blur_kernel_ms
                      << " ms, sobel=" << timing.sobel_kernel_ms
                      << " ms, total=" << timing.total_kernel_ms << " ms\n"
                      << "Timing (GPU e2e):    " << timing.end_to_end_ms
                      << " ms (H2D + kernels + D2H)\n";

            if (verify) {
                std::vector<unsigned char> cpu_blur(n, 0);
                std::vector<unsigned char> cpu_edges(n, 0);
                gaussian_blur_cpu(img.data.data(), cpu_blur.data(), img.width, img.height, ksize);
                sobel_cpu(cpu_blur.data(), cpu_edges.data(), img.width, img.height);

                const VerifyResult blur_res = compare_images(cpu_blur.data(), blurred.data(), n);
                const VerifyResult edges_res = compare_images(cpu_edges.data(), edges.data(), n);
                print_verify_result("blur", blur_res);
                print_verify_result("edges", edges_res);

                if (!blur_res.passed() || !edges_res.passed()) {
                    exit_code = 1;
                }
            }
#endif
        }

        const std::string blur_path = out_prefix + "_blur.pgm";
        const std::string edges_path = out_prefix + "_edges.pgm";
        write_pgm(blur_path, img.width, img.height, blurred);
        write_pgm(edges_path, img.width, img.height, edges);
        std::cout << "Output: " << blur_path << ", " << edges_path << "\n";

        if (debug) {
            print_gaussian_kernel(ksize);
            print_matrix_u8("Input", img.data, img.width, img.height);
            print_matrix_u8("Gaussian Blur", blurred, img.width, img.height);
            print_matrix_u8("Sobel Edges", edges, img.width, img.height);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }

    return exit_code;
}
