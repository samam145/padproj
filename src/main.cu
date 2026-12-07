#include "cpu_ref.h"
#include "cuda_utils.h"
#include "io_pgm.h"
#include "nvtx_utils.h"
#include "timing.h"
#include "verify.h"

#ifndef CPU_ONLY
#include "gpu_naive.h"
#include "gpu_separable.h"
#include "gpu_stage3.h"
#include "gpu_streams.h"
#include "gpu_tiled.h"
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define PADPROJ_STR_HELPER(x) #x
#define PADPROJ_STR(x) PADPROJ_STR_HELPER(x)
#ifndef CUDA_ARCH_NAME
#define CUDA_ARCH_NAME sm_75
#endif

namespace {

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog
        << " --in <input.pgm> [--ksize 3|5|7] "
           "[--mode cpu|naive|tiled|tiled_global|stage3|separable|streams|bench|bench_ext|profile] "
           "[--block 8|16|32] [--thresh 0..255] [--batch N] [--streams N] "
           "[--out-prefix <prefix>] [--runs <N>] [--verify] [--debug]\n"
        << "Options:\n"
        << "  --in <path>          Input 8-bit binary PGM (P5) file (required unless bench/profile)\n"
        << "  --ksize <3|5|7>      Gaussian kernel size (default: 5)\n"
        << "  --mode <mode>        cpu | naive | tiled | tiled_global | stage3 | separable | streams | bench | bench_ext | profile\n"
        << "  --block <8|16|32>    CUDA thread block dimension (BxB, default: 16)\n"
        << "  --thresh <0..255>    Binary threshold for --mode stage3 (default: 100)\n"
        << "  --batch <N>          Batch image count for --mode streams (default: 16)\n"
        << "  --streams <N>        CUDA stream count for --mode streams (default: 3)\n"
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

struct CpuBenchResult {
    double blur_ms = 0.0;
    double sobel_ms = 0.0;
    double total_ms = 0.0;
    double total_std_ms = 0.0;
    std::vector<unsigned char> blurred;
    std::vector<unsigned char> edges;
};

CpuBenchResult run_cpu_timed(const ImagePGM& img, int ksize, int runs) {
    const std::size_t n =
        static_cast<std::size_t>(img.width) * static_cast<std::size_t>(img.height);
    CpuBenchResult res;
    res.blurred.assign(n, 0);
    res.edges.assign(n, 0);

    // 1 warm-up run (discarded).
    gaussian_blur_cpu(img.data.data(), res.blurred.data(), img.width, img.height, ksize);
    sobel_cpu(res.blurred.data(), res.edges.data(), img.width, img.height);

    CpuTimer timer;
    std::vector<double> blur_samples;
    std::vector<double> sobel_samples;
    std::vector<double> total_samples;
    blur_samples.reserve(static_cast<std::size_t>(runs));
    sobel_samples.reserve(static_cast<std::size_t>(runs));
    total_samples.reserve(static_cast<std::size_t>(runs));

    for (int r = 0; r < runs; ++r) {
        NVTX_RANGE("CPU_TimedRun");
        double b_ms = 0.0;
        {
            NVTX_RANGE("CPU_GaussianBlur");
            timer.start();
            gaussian_blur_cpu(img.data.data(), res.blurred.data(), img.width, img.height, ksize);
            b_ms = timer.stop_ms();
        }

        double s_ms = 0.0;
        {
            NVTX_RANGE("CPU_Sobel");
            timer.start();
            sobel_cpu(res.blurred.data(), res.edges.data(), img.width, img.height);
            s_ms = timer.stop_ms();
        }

        blur_samples.push_back(b_ms);
        sobel_samples.push_back(s_ms);
        total_samples.push_back(b_ms + s_ms);
    }

    double unused_std = 0.0;
    compute_mean_std(blur_samples, res.blur_ms, unused_std);
    compute_mean_std(sobel_samples, res.sobel_ms, unused_std);
    compute_mean_std(total_samples, res.total_ms, res.total_std_ms);
    return res;
}

#ifndef CPU_ONLY

struct BenchRow {
    std::string experiment;
    int image_size = 0;
    int ksize = 5;
    int block = 0;
    std::string version;
    double cpu_ms = 0.0;
    double kernel_ms = 0.0;
    double e2e_ms = 0.0;
    double h2d_ms = 0.0;
    double d2h_ms = 0.0;
    double speedup_kernel = 0.0;
    double speedup_e2e = 0.0;
    int max_diff = 0;
    double blur_ms = 0.0;
    double sobel_ms = 0.0;
    double cpu_std_ms = 0.0;
    double kernel_std_ms = 0.0;
    double e2e_std_ms = 0.0;
};

void write_csv_header(std::ostream& os) {
    os << "experiment,image_size,ksize,block,version,"
          "cpu_ms,kernel_ms,e2e_ms,h2d_ms,d2h_ms,"
          "speedup_kernel,speedup_e2e,max_diff,"
          "blur_ms,sobel_ms,cpu_std_ms,kernel_std_ms,e2e_std_ms\n";
}

void write_csv_row(std::ostream& os, const BenchRow& r) {
    os << r.experiment << ","
       << r.image_size << ","
       << r.ksize << ","
       << r.block << ","
       << r.version << ","
       << std::fixed << std::setprecision(4)
       << r.cpu_ms << ","
       << r.kernel_ms << ","
       << r.e2e_ms << ","
       << r.h2d_ms << ","
       << r.d2h_ms << ","
       << std::setprecision(3)
       << r.speedup_kernel << ","
       << r.speedup_e2e << ","
       << r.max_diff << ","
       << std::setprecision(4)
       << r.blur_ms << ","
       << r.sobel_ms << ","
       << r.cpu_std_ms << ","
       << r.kernel_std_ms << ","
       << r.e2e_std_ms << "\n";
}

void write_setup_info(const std::string& path, int runs) {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    int runtime_ver = 0;
    int driver_ver = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));
    CUDA_CHECK(cudaDriverGetVersion(&driver_ver));

    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open setup file for writing: " + path);
    }

    out << "GPU Model:               " << prop.name << "\n"
        << "Compute Capability:      " << prop.major << "." << prop.minor << "\n"
        << "Multiprocessors (SMs):   " << prop.multiProcessorCount << "\n"
        << "Global Memory (MB):      " << (prop.totalGlobalMem / (1024ULL * 1024ULL)) << "\n"
        << "Shared Mem / Block (B):  " << prop.sharedMemPerBlock << "\n"
        << "Max Threads / Block:     " << prop.maxThreadsPerBlock << "\n"
        << "Warp Size:               " << prop.warpSize << "\n"
        << "CUDA Driver Version:     " << (driver_ver / 1000) << "." << ((driver_ver % 100) / 10) << "\n"
        << "CUDA Runtime Version:    " << (runtime_ver / 1000) << "." << ((runtime_ver % 100) / 10) << "\n"
        << "Build Command / Flags:   nvcc -O2 -std=c++17 -arch=" << PADPROJ_STR(CUDA_ARCH_NAME) << " --fmad=false\n"
        << "Timed Runs per Config:   " << runs << " (+1 warmup discarded)\n";
}

int run_benchmark_suite(int runs) {
    std::filesystem::create_directories("results/plots");
    write_setup_info("results/setup.txt", runs);
    std::cout << "Wrote GPU & build metadata to results/setup.txt\n";

    std::map<int, ImagePGM> image_cache;
    std::map<std::pair<int, int>, CpuBenchResult> cpu_cache;

    auto get_image = [&](int sz) -> const ImagePGM& {
        auto it = image_cache.find(sz);
        if (it != image_cache.end()) {
            return it->second;
        }
        const std::string path =
            (sz == 16) ? "images/in/debug_16x16.pgm"
                       : ("images/in/natural_" + std::to_string(sz) + ".pgm");
        if (!std::filesystem::exists(path)) {
            throw std::runtime_error(
                "Missing test image " + path + " (run `python3 tools/gen_images.py` first).");
        }
        ImagePGM loaded = read_pgm(path);
        auto inserted = image_cache.emplace(sz, std::move(loaded));
        return inserted.first->second;
    };

    auto get_cpu = [&](int sz, int ksize) -> const CpuBenchResult& {
        const auto key = std::make_pair(sz, ksize);
        auto it = cpu_cache.find(key);
        if (it != cpu_cache.end()) {
            return it->second;
        }
        const ImagePGM& img = get_image(sz);
        std::cout << "  [CPU baseline] size=" << sz << "x" << sz
                  << " ksize=" << ksize << " ..." << std::flush;
        CpuBenchResult res = run_cpu_timed(img, ksize, runs);
        std::cout << " " << std::fixed << std::setprecision(3)
                  << res.total_ms << " ms (std=" << res.total_std_ms << ")\n";
        auto inserted = cpu_cache.emplace(key, std::move(res));
        return inserted.first->second;
    };

    std::vector<BenchRow> all_rows;
    bool all_verified = true;

    auto record_cpu_row = [&](const std::string& exp, int sz, int ksize) {
        const CpuBenchResult& cpu = get_cpu(sz, ksize);
        BenchRow r;
        r.experiment = exp;
        r.image_size = sz;
        r.ksize = ksize;
        r.block = 0;
        r.version = "cpu";
        r.cpu_ms = cpu.total_ms;
        r.kernel_ms = cpu.total_ms;
        r.e2e_ms = cpu.total_ms;
        r.h2d_ms = 0.0;
        r.d2h_ms = 0.0;
        r.speedup_kernel = 1.0;
        r.speedup_e2e = 1.0;
        r.max_diff = 0;
        r.blur_ms = cpu.blur_ms;
        r.sobel_ms = cpu.sobel_ms;
        r.cpu_std_ms = cpu.total_std_ms;
        r.kernel_std_ms = cpu.total_std_ms;
        r.e2e_std_ms = cpu.total_std_ms;
        all_rows.push_back(r);
    };

    auto record_gpu_row = [&](const std::string& exp,
                              int sz,
                              int ksize,
                              int block,
                              const std::string& version) {
        const ImagePGM& img = get_image(sz);
        const CpuBenchResult& cpu = get_cpu(sz, ksize);
        const std::size_t n =
            static_cast<std::size_t>(img.width) * static_cast<std::size_t>(img.height);
        std::vector<unsigned char> blurred(n, 0);
        std::vector<unsigned char> edges(n, 0);

        GpuPipelineTiming t{};
        if (version == "naive") {
            t = run_pipeline_naive_gpu(img.data.data(), blurred.data(), edges.data(),
                                       img.width, img.height, ksize, block, runs);
        } else if (version == "tiled") {
            t = run_pipeline_tiled_gpu(img.data.data(), blurred.data(), edges.data(),
                                       img.width, img.height, ksize, block, runs);
        } else if (version == "tiled_global") {
            t = run_pipeline_tiled_global_gpu(img.data.data(), blurred.data(), edges.data(),
                                              img.width, img.height, ksize, block, runs);
        } else {
            throw std::invalid_argument("Unknown benchmark GPU version: " + version);
        }

        const VerifyResult b_ver = compare_images(cpu.blurred.data(), blurred.data(), n);
        const VerifyResult e_ver = compare_images(cpu.edges.data(), edges.data(), n);
        const int max_diff = std::max(b_ver.max_abs_diff, e_ver.max_abs_diff);
        if (!b_ver.passed() || !e_ver.passed()) {
            all_verified = false;
        }

        BenchRow r;
        r.experiment = exp;
        r.image_size = sz;
        r.ksize = ksize;
        r.block = block;
        r.version = version;
        r.cpu_ms = cpu.total_ms;
        r.kernel_ms = t.total_kernel_ms;
        r.e2e_ms = t.end_to_end_ms;
        r.h2d_ms = t.h2d_ms;
        r.d2h_ms = t.d2h_ms;
        r.speedup_kernel = (t.total_kernel_ms > 0.0) ? (cpu.total_ms / t.total_kernel_ms) : 0.0;
        r.speedup_e2e = (t.end_to_end_ms > 0.0) ? (cpu.total_ms / t.end_to_end_ms) : 0.0;
        r.max_diff = max_diff;
        r.blur_ms = t.blur_kernel_ms;
        r.sobel_ms = t.sobel_kernel_ms;
        r.cpu_std_ms = cpu.total_std_ms;
        r.kernel_std_ms = t.total_kernel_std_ms;
        r.e2e_std_ms = t.end_to_end_std_ms;
        all_rows.push_back(r);

        std::cout << "  [" << exp << "] " << version
                  << " size=" << sz << " k=" << ksize << " b=" << block
                  << " | kern=" << std::fixed << std::setprecision(3) << r.kernel_ms
                  << " ms (x" << std::setprecision(1) << r.speedup_kernel << ")"
                  << " | e2e=" << std::setprecision(3) << r.e2e_ms
                  << " ms (x" << std::setprecision(1) << r.speedup_e2e << ")"
                  << " | max_diff=" << r.max_diff << "\n";
    };

    // Experiment 1: Image size scaling (512, 1024, 2048, 4096; k=5, block=16)
    std::cout << "\n=== Experiment 1: Image Size Scaling ===\n";
    for (int sz : {512, 1024, 2048, 4096}) {
        record_cpu_row("exp1_image_size", sz, 5);
        record_gpu_row("exp1_image_size", sz, 5, 16, "naive");
        record_gpu_row("exp1_image_size", sz, 5, 16, "tiled");
    }

    // Experiment 2: Block size sweep (8, 16, 32 on 2048x2048; k=5)
    std::cout << "\n=== Experiment 2: Block Size Sweep ===\n";
    for (int b : {8, 16, 32}) {
        record_gpu_row("exp2_block_size", 2048, 5, b, "naive");
        record_gpu_row("exp2_block_size", 2048, 5, b, "tiled");
    }

    // Experiment 3: Filter size sweep (3, 5, 7 on 2048x2048; block=16)
    std::cout << "\n=== Experiment 3: Filter Size Sweep ===\n";
    for (int k : {3, 5, 7}) {
        record_cpu_row("exp3_filter_size", 2048, k);
        record_gpu_row("exp3_filter_size", 2048, k, 16, "naive");
        record_gpu_row("exp3_filter_size", 2048, k, 16, "tiled");
    }

    // Experiment 4: Naive vs Tiled ablation (shared memory vs constant memory + small-image case)
    std::cout << "\n=== Experiment 4: Naive vs Tiled Ablation ===\n";
    for (int k : {3, 5, 7}) {
        record_gpu_row("exp4_naive_vs_tiled", 2048, k, 16, "naive");
        record_gpu_row("exp4_naive_vs_tiled", 2048, k, 16, "tiled_global");
        record_gpu_row("exp4_naive_vs_tiled", 2048, k, 16, "tiled");
    }
    // Small-image low-gain case (128x128, k=3)
    record_gpu_row("exp4_naive_vs_tiled", 128, 3, 16, "naive");
    record_gpu_row("exp4_naive_vs_tiled", 128, 3, 16, "tiled_global");
    record_gpu_row("exp4_naive_vs_tiled", 128, 3, 16, "tiled");

    // Experiment 5: Kernel vs End-to-End & break-even size (16..4096; k=5, block=16)
    std::cout << "\n=== Experiment 5: Kernel vs End-to-End & Break-Even Size ===\n";
    for (int sz : {16, 64, 128, 256, 512, 1024, 2048, 4096}) {
        record_cpu_row("exp5_kernel_vs_e2e", sz, 5);
        record_gpu_row("exp5_kernel_vs_e2e", sz, 5, 16, "naive");
        record_gpu_row("exp5_kernel_vs_e2e", sz, 5, 16, "tiled");
    }

    // Write master CSV + per-experiment CSVs
    const std::string master_csv = "results/benchmarks.csv";
    std::ofstream master_out(master_csv);
    if (!master_out) {
        throw std::runtime_error("Failed to open " + master_csv + " for writing.");
    }
    write_csv_header(master_out);

    std::map<std::string, std::vector<BenchRow>> by_exp;
    for (const BenchRow& r : all_rows) {
        write_csv_row(master_out, r);
        by_exp[r.experiment].push_back(r);
    }

    for (const auto& kv : by_exp) {
        const std::string exp_csv = "results/" + kv.first + ".csv";
        std::ofstream exp_out(exp_csv);
        if (!exp_out) {
            throw std::runtime_error("Failed to open " + exp_csv + " for writing.");
        }
        write_csv_header(exp_out);
        for (const BenchRow& r : kv.second) {
            write_csv_row(exp_out, r);
        }
    }

    std::cout << "\nWrote " << all_rows.size() << " rows to " << master_csv
              << " and per-experiment CSVs in results/.\n"
              << "Overall verification: " << (all_verified ? "ALL PASS (max_diff <= 1)" : "FAIL")
              << "\n";

    return all_verified ? 0 : 1;
}

int run_profile_occupancy() {
    std::filesystem::create_directories("profiling/screenshots");

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    int mem_clk_khz = 0;
    int bus_width_bits = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, device));

    // Peak theoretical DRAM bandwidth (DDR = 2x memory clock rate * bus width in bytes).
    const double peak_bw_gbps =
        2.0 * static_cast<double>(mem_clk_khz) * 1000.0 *
        (static_cast<double>(bus_width_bits) / 8.0) / 1.0e9;

    const std::string out_path = "profiling/occupancy_report.txt";
    std::ofstream fout(out_path);
    if (!fout) {
        throw std::runtime_error("Failed to open " + out_path + " for writing.");
    }

    auto write_all = [&](std::ostream& os) {
        os << "=== CUDA Device & Theoretical Occupancy Report ===\n"
           << "GPU Model:                 " << prop.name << "\n"
           << "Compute Capability:        " << prop.major << "." << prop.minor << "\n"
           << "SM Count:                  " << prop.multiProcessorCount << "\n"
           << "Max Threads / SM:          " << prop.maxThreadsPerMultiProcessor << "\n"
           << "Max Shared Mem / SM (B):   " << prop.sharedMemPerMultiprocessor << "\n"
           << "Max Shared Mem / Block (B):" << prop.sharedMemPerBlock << "\n"
           << "Memory Clock (kHz):        " << mem_clk_khz << "\n"
           << "Memory Bus Width (bits):   " << bus_width_bits << "\n"
           << std::fixed << std::setprecision(2)
           << "Peak DRAM Bandwidth (GB/s):" << peak_bw_gbps << "\n";
        print_occupancy_report_naive(os);
        print_occupancy_report_tiled(os);
    };

    write_all(std::cout);
    write_all(fout);
    std::cout << "\nSaved occupancy report to " << out_path << "\n";
    return 0;
}

int run_ext_benchmark_suite(int runs, unsigned char thresh, int batch_size, int num_streams) {
    std::filesystem::create_directories("results/plots");
    const std::string csv_path = "results/ext_benchmarks.csv";
    std::ofstream out(csv_path);
    if (!out) {
        throw std::runtime_error("Failed to open " + csv_path + " for writing.");
    }

    out << "experiment,image_size,ksize,block,version,blur_ms,sobel_ms,extra_ms,"
           "kernel_ms,e2e_ms,h2d_ms,d2h_ms,max_diff\n";

    std::map<int, ImagePGM> img_cache;
    auto get_img = [&](int sz) -> const ImagePGM& {
        auto it = img_cache.find(sz);
        if (it != img_cache.end()) return it->second;
        const std::string path = "images/in/natural_" + std::to_string(sz) + ".pgm";
        if (!std::filesystem::exists(path)) {
            throw std::runtime_error("Missing " + path + " (run python3 tools/gen_images.py).");
        }
        auto ins = img_cache.emplace(sz, read_pgm(path));
        return ins.first->second;
    };

    bool all_ok = true;

    auto write_row = [&](const std::string& exp, int sz, int k, int b, const std::string& ver,
                         double blur_ms, double sobel_ms, double extra_ms,
                         double kern_ms, double e2e_ms, double h2d_ms, double d2h_ms, int md) {
        out << exp << "," << sz << "," << k << "," << b << "," << ver << ","
            << std::fixed << std::setprecision(4)
            << blur_ms << "," << sobel_ms << "," << extra_ms << ","
            << kern_ms << "," << e2e_ms << "," << h2d_ms << "," << d2h_ms << ","
            << md << "\n";
    };

    // Ext 1a: Separable vs 2D Tiled vs Naive across image sizes (ksize=5, block=16)
    std::cout << "\n=== Ext 1a: Separable vs 2D Tiled vs Naive (Size Scaling, k=5) ===\n";
    for (int sz : {512, 1024, 2048, 4096}) {
        const ImagePGM& img = get_img(sz);
        const std::size_t n = static_cast<std::size_t>(sz) * static_cast<std::size_t>(sz);
        std::vector<unsigned char> cb(n), ce(n), cb_sep(n), ce_sep(n), gb(n), ge(n);
        gaussian_blur_cpu(img.data.data(), cb.data(), sz, sz, 5);
        sobel_cpu(cb.data(), ce.data(), sz, sz);
        gaussian_blur_separable_cpu(img.data.data(), cb_sep.data(), sz, sz, 5);
        sobel_cpu(cb_sep.data(), ce_sep.data(), sz, sz);

        for (const char* ver_c : {"naive", "tiled", "separable"}) {
            const std::string ver(ver_c);
            GpuPipelineTiming t{};
            if (ver == "naive") {
                t = run_pipeline_naive_gpu(img.data.data(), gb.data(), ge.data(), sz, sz, 5, 16, runs);
            } else if (ver == "tiled") {
                t = run_pipeline_tiled_gpu(img.data.data(), gb.data(), ge.data(), sz, sz, 5, 16, runs);
            } else {
                t = run_pipeline_separable_gpu(img.data.data(), gb.data(), ge.data(), sz, sz, 5, 16, runs);
            }
            const unsigned char* ref_b = (ver == "separable") ? cb_sep.data() : cb.data();
            const unsigned char* ref_e = (ver == "separable") ? ce_sep.data() : ce.data();
            const VerifyResult vb = compare_images(ref_b, gb.data(), n);
            const VerifyResult ve = compare_images(ref_e, ge.data(), n);
            const VerifyResult vb2d = compare_images(cb.data(), gb.data(), n);
            const int md = std::max(vb.max_abs_diff, ve.max_abs_diff);
            if (!vb.passed() || !ve.passed() || !vb2d.passed()) all_ok = false;
            write_row("ext1_sep_size", sz, 5, 16, ver,
                      t.blur_kernel_ms, t.sobel_kernel_ms, 0.0,
                      t.total_kernel_ms, t.end_to_end_ms, t.h2d_ms, t.d2h_ms, md);
            std::cout << "  size=" << sz << " " << ver << ": blur=" << std::fixed
                      << std::setprecision(3) << t.blur_kernel_ms << " ms, total_kern="
                      << t.total_kernel_ms << " ms, max_diff=" << md;
            if (ver == "separable") {
                std::cout << " (blur_vs_2d=" << vb2d.max_abs_diff << ")";
            }
            std::cout << "\n";
        }
    }

    // Ext 1b: Separable vs 2D Tiled vs Naive across filter sizes (2048x2048, block=16)
    std::cout << "\n=== Ext 1b: Separable vs 2D Tiled vs Naive (Filter Size, 2048x2048) ===\n";
    {
        const int sz = 2048;
        const ImagePGM& img = get_img(sz);
        const std::size_t n = static_cast<std::size_t>(sz) * static_cast<std::size_t>(sz);
        std::vector<unsigned char> cb(n), ce(n), cb_sep(n), ce_sep(n), gb(n), ge(n);
        for (int k : {3, 5, 7}) {
            gaussian_blur_cpu(img.data.data(), cb.data(), sz, sz, k);
            sobel_cpu(cb.data(), ce.data(), sz, sz);
            gaussian_blur_separable_cpu(img.data.data(), cb_sep.data(), sz, sz, k);
            sobel_cpu(cb_sep.data(), ce_sep.data(), sz, sz);
            for (const char* ver_c : {"naive", "tiled", "separable"}) {
                const std::string ver(ver_c);
                GpuPipelineTiming t{};
                if (ver == "naive") {
                    t = run_pipeline_naive_gpu(img.data.data(), gb.data(), ge.data(), sz, sz, k, 16, runs);
                } else if (ver == "tiled") {
                    t = run_pipeline_tiled_gpu(img.data.data(), gb.data(), ge.data(), sz, sz, k, 16, runs);
                } else {
                    t = run_pipeline_separable_gpu(img.data.data(), gb.data(), ge.data(), sz, sz, k, 16, runs);
                }
                const unsigned char* ref_b = (ver == "separable") ? cb_sep.data() : cb.data();
                const unsigned char* ref_e = (ver == "separable") ? ce_sep.data() : ce.data();
                const VerifyResult vb = compare_images(ref_b, gb.data(), n);
                const VerifyResult ve = compare_images(ref_e, ge.data(), n);
                const VerifyResult vb2d = compare_images(cb.data(), gb.data(), n);
                const int md = std::max(vb.max_abs_diff, ve.max_abs_diff);
                if (!vb.passed() || !ve.passed() || !vb2d.passed()) all_ok = false;
                write_row("ext1_sep_ksize", sz, k, 16, ver,
                          t.blur_kernel_ms, t.sobel_kernel_ms, 0.0,
                          t.total_kernel_ms, t.end_to_end_ms, t.h2d_ms, t.d2h_ms, md);
                std::cout << "  ksize=" << k << " " << ver << ": blur=" << std::fixed
                          << std::setprecision(3) << t.blur_kernel_ms << " ms, total_kern="
                          << t.total_kernel_ms << " ms, max_diff=" << md;
                if (ver == "separable") {
                    std::cout << " (blur_vs_2d=" << vb2d.max_abs_diff << ")";
                }
                std::cout << "\n";
            }
        }
    }

    // Ext 2: Stage 3 (blur + sobel + binary threshold) at 2048x2048 and 4096x4096
    std::cout << "\n=== Ext 2: Stage 3 Binary Threshold Overhead (k=5, thresh=" << static_cast<int>(thresh) << ") ===\n";
    for (int sz : {2048, 4096}) {
        const ImagePGM& img = get_img(sz);
        const std::size_t n = static_cast<std::size_t>(sz) * static_cast<std::size_t>(sz);
        std::vector<unsigned char> cb(n), ce(n), ct(n), gb(n), ge(n), gt(n);
        gaussian_blur_cpu(img.data.data(), cb.data(), sz, sz, 5);
        sobel_cpu(cb.data(), ce.data(), sz, sz);
        threshold_cpu(ce.data(), ct.data(), sz, sz, thresh);

        const Stage3Timing t = run_pipeline_stage3_gpu(
            img.data.data(), gb.data(), ge.data(), gt.data(), sz, sz, 5, 16, thresh, runs);
        const VerifyResult vb = compare_images(cb.data(), gb.data(), n);
        const VerifyResult ve = compare_images(ce.data(), ge.data(), n);
        const VerifyResult vt = compare_images(ct.data(), gt.data(), n);
        const int md = std::max({vb.max_abs_diff, ve.max_abs_diff, vt.max_abs_diff});
        if (!vb.passed() || !ve.passed() || !vt.passed()) all_ok = false;
        write_row("ext2_stage3", sz, 5, 16, "stage3",
                  t.blur_kernel_ms, t.sobel_kernel_ms, t.thresh_kernel_ms,
                  t.total_kernel_ms, t.end_to_end_ms, t.h2d_ms, t.d2h_ms, md);
        std::cout << "  size=" << sz << " stage3: blur=" << std::fixed << std::setprecision(3)
                  << t.blur_kernel_ms << " ms, sobel=" << t.sobel_kernel_ms
                  << " ms, thresh=" << t.thresh_kernel_ms << " ms, max_diff=" << md << "\n";
    }

    // Ext 3: Pinned memory + Multi-stream batching (16 images at 1024x1024 and 2048x2048)
    std::cout << "\n=== Ext 3: Pinned Memory + " << num_streams << "-Stream Batching (batch=" << batch_size << ") ===\n";
    for (int sz : {1024, 2048}) {
        const ImagePGM& img = get_img(sz);
        const std::size_t n = static_cast<std::size_t>(sz) * static_cast<std::size_t>(sz);
        std::vector<unsigned char> cb(n), ce(n), gb(n), ge(n);
        gaussian_blur_cpu(img.data.data(), cb.data(), sz, sz, 5);
        sobel_cpu(cb.data(), ce.data(), sz, sz);

        const StreamBatchTiming st = run_pipeline_streams_gpu(
            img.data.data(), gb.data(), ge.data(), sz, sz, 5, 16, batch_size, num_streams, runs);
        const VerifyResult vb = compare_images(cb.data(), gb.data(), n);
        const VerifyResult ve = compare_images(ce.data(), ge.data(), n);
        const int md = std::max(vb.max_abs_diff, ve.max_abs_diff);
        if (!vb.passed() || !ve.passed()) all_ok = false;

        write_row("ext3_streams", sz, 5, 16, "pageable_1stream",
                  0.0, 0.0, static_cast<double>(batch_size), 0.0, st.pageable_seq_ms, 0.0, 0.0, md);
        write_row("ext3_streams", sz, 5, 16, "pinned_1stream",
                  0.0, 0.0, static_cast<double>(batch_size), 0.0, st.pinned_seq_ms, 0.0, 0.0, md);
        write_row("ext3_streams", sz, 5, 16, "pinned_3streams",
                  0.0, 0.0, static_cast<double>(batch_size), 0.0, st.pinned_multi_ms, 0.0, 0.0, md);

        std::cout << "  size=" << sz << " (batch=" << batch_size << "): pageable=" << std::fixed
                  << std::setprecision(2) << st.pageable_seq_ms << " ms, pinned_1s="
                  << st.pinned_seq_ms << " ms (x" << st.speedup_pinned_vs_pageable
                  << "), pinned_" << num_streams << "s=" << st.pinned_multi_ms
                  << " ms (x" << st.speedup_streams_vs_pageable << " vs pageable, max_diff=" << md << ")\n";
    }

    std::cout << "\nWrote Step 06 extension benchmarks to " << csv_path
              << " | Verification: " << (all_ok ? "ALL PASS" : "FAIL") << "\n";
    return all_ok ? 0 : 1;
}

#endif // CPU_ONLY

} // namespace

int main(int argc, char** argv) {
    std::string in_path;
    std::string mode = "cpu";
    std::string out_prefix = "images/out/out";
    int ksize = 5;
    int block_size = 16;
    int runs = 10;
    int thresh_val = 100;
    int batch_size = 16;
    int num_streams = 3;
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
        } else if (arg == "--thresh" && i + 1 < argc) {
            thresh_val = std::atoi(argv[++i]);
        } else if (arg == "--batch" && i + 1 < argc) {
            batch_size = std::atoi(argv[++i]);
        } else if (arg == "--streams" && i + 1 < argc) {
            num_streams = std::atoi(argv[++i]);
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

    if (ksize != 3 && ksize != 5 && ksize != 7) {
        std::cerr << "Error: --ksize must be 3, 5, or 7 (got " << ksize << ").\n";
        return 1;
    }

    if (block_size != 8 && block_size != 16 && block_size != 32) {
        std::cerr << "Error: --block must be 8, 16, or 32 (got " << block_size << ").\n";
        return 1;
    }

    if (thresh_val < 0 || thresh_val > 255) {
        std::cerr << "Error: --thresh must be in 0..255 (got " << thresh_val << ").\n";
        return 1;
    }

    if (batch_size < 1 || num_streams < 1) {
        std::cerr << "Error: --batch and --streams must be >= 1.\n";
        return 1;
    }

    if (runs < 1) {
        std::cerr << "Error: --runs must be >= 1 (got " << runs << ").\n";
        return 1;
    }

    if (mode != "cpu" && mode != "naive" && mode != "tiled" &&
        mode != "tiled_global" && mode != "stage3" && mode != "separable" &&
        mode != "streams" && mode != "bench" && mode != "bench_ext" &&
        mode != "profile") {
        std::cerr << "Error: mode '" << mode
                  << "' is not supported.\n";
        return 1;
    }

    const unsigned char thresh = static_cast<unsigned char>(thresh_val);

    if (mode == "bench") {
#ifdef CPU_ONLY
        std::cerr << "Error: --mode bench requires a CUDA build (`make`).\n";
        return 1;
#else
        try {
            return run_benchmark_suite(runs);
        } catch (const std::exception& ex) {
            std::cerr << "Benchmark error: " << ex.what() << "\n";
            return 1;
        }
#endif
    }

    if (mode == "bench_ext") {
#ifdef CPU_ONLY
        std::cerr << "Error: --mode bench_ext requires a CUDA build (`make`).\n";
        return 1;
#else
        try {
            return run_ext_benchmark_suite(runs, thresh, batch_size, num_streams);
        } catch (const std::exception& ex) {
            std::cerr << "Extension benchmark error: " << ex.what() << "\n";
            return 1;
        }
#endif
    }

    if (mode == "profile") {
#ifdef CPU_ONLY
        std::cerr << "Error: --mode profile requires a CUDA build (`make`).\n";
        return 1;
#else
        try {
            return run_profile_occupancy();
        } catch (const std::exception& ex) {
            std::cerr << "Profile error: " << ex.what() << "\n";
            return 1;
        }
#endif
    }

    if (in_path.empty()) {
        std::cerr << "Error: --in <input.pgm> is required.\n";
        print_usage(argv[0]);
        return 1;
    }

    int exit_code = 0;

    try {
        ImagePGM img;
        {
            NVTX_RANGE("IO_ReadPGM");
            img = read_pgm(in_path);
        }
        const std::size_t n =
            static_cast<std::size_t>(img.width) * static_cast<std::size_t>(img.height);
        std::vector<unsigned char> blurred(n, 0);
        std::vector<unsigned char> edges(n, 0);
        std::vector<unsigned char> threshed;

        if (mode == "cpu") {
            const CpuBenchResult cpu = run_cpu_timed(img, ksize, runs);
            blurred = cpu.blurred;
            edges = cpu.edges;
            threshed.resize(n, 0);
            threshold_cpu(edges.data(), threshed.data(), img.width, img.height, thresh);

            std::cout << "Input:  " << in_path << " (" << img.width << "x" << img.height << ")\n"
                      << "Mode:   " << mode << " | ksize=" << ksize << " | runs=" << runs
                      << " (+1 warmup)\n"
                      << std::fixed << std::setprecision(3)
                      << "Timing (CPU): blur=" << cpu.blur_ms << " ms, sobel=" << cpu.sobel_ms
                      << " ms, total=" << cpu.total_ms << " ms (std=" << cpu.total_std_ms
                      << " ms)\n";

            if (verify) {
                std::cout << "Verify: CPU mode is the reference implementation.\n";
            }
        } else {
#ifdef CPU_ONLY
            (void)thresh;
            (void)batch_size;
            (void)num_streams;
            std::cerr << "Error: binary was compiled with CPU_ONLY; rebuild with nvcc "
                         "(`make`) to run --mode " << mode << ".\n";
            return 1;
#else
            if (mode == "stage3") {
                threshed.assign(n, 0);
                const Stage3Timing timing = run_pipeline_stage3_gpu(
                    img.data.data(), blurred.data(), edges.data(), threshed.data(),
                    img.width, img.height, ksize, block_size, thresh, runs);

                std::cout << "Input:  " << in_path << " (" << img.width << "x" << img.height << ")\n"
                          << "Mode:   stage3 | ksize=" << ksize
                          << " | block=" << block_size << "x" << block_size
                          << " | thresh=" << static_cast<int>(thresh)
                          << " | runs=" << runs << " (+1 warmup)\n"
                          << std::fixed << std::setprecision(3)
                          << "Timing (GPU kernel): blur=" << timing.blur_kernel_ms
                          << " ms, sobel=" << timing.sobel_kernel_ms
                          << " ms, thresh=" << timing.thresh_kernel_ms
                          << " ms, total=" << timing.total_kernel_ms
                          << " ms (std=" << timing.total_kernel_std_ms << " ms)\n"
                          << "Timing (GPU e2e):    " << timing.end_to_end_ms
                          << " ms (h2d=" << timing.h2d_ms << " ms, d2h=" << timing.d2h_ms << " ms)\n";
            } else if (mode == "streams") {
                const StreamBatchTiming st = run_pipeline_streams_gpu(
                    img.data.data(), blurred.data(), edges.data(),
                    img.width, img.height, ksize, block_size, batch_size, num_streams, runs);

                std::cout << "Input:  " << in_path << " (" << img.width << "x" << img.height << ")\n"
                          << "Mode:   streams | ksize=" << ksize
                          << " | block=" << block_size << "x" << block_size
                          << " | batch=" << st.batch_size
                          << " | streams=" << st.num_streams
                          << " | runs=" << runs << " (+1 warmup)\n"
                          << std::fixed << std::setprecision(3)
                          << "Batch Pageable (1 stream):    " << st.pageable_seq_ms
                          << " ms (" << (st.pageable_seq_ms / st.batch_size) << " ms/img)\n"
                          << "Batch Pinned   (1 stream):    " << st.pinned_seq_ms
                          << " ms (" << (st.pinned_seq_ms / st.batch_size) << " ms/img, "
                          << std::setprecision(2) << st.speedup_pinned_vs_pageable << "x vs pageable)\n"
                          << std::setprecision(3)
                          << "Batch Pinned   (" << st.num_streams << " streams):   " << st.pinned_multi_ms
                          << " ms (" << (st.pinned_multi_ms / st.batch_size) << " ms/img, "
                          << std::setprecision(2) << st.speedup_streams_vs_pageable << "x vs pageable, "
                          << st.speedup_streams_vs_pinned << "x vs pinned-1s)\n";
            } else {
                GpuPipelineTiming timing{};
                if (mode == "naive") {
                    timing = run_pipeline_naive_gpu(
                        img.data.data(), blurred.data(), edges.data(),
                        img.width, img.height, ksize, block_size, runs);
                } else if (mode == "tiled") {
                    timing = run_pipeline_tiled_gpu(
                        img.data.data(), blurred.data(), edges.data(),
                        img.width, img.height, ksize, block_size, runs);
                } else if (mode == "tiled_global") {
                    timing = run_pipeline_tiled_global_gpu(
                        img.data.data(), blurred.data(), edges.data(),
                        img.width, img.height, ksize, block_size, runs);
                } else {
                    timing = run_pipeline_separable_gpu(
                        img.data.data(), blurred.data(), edges.data(),
                        img.width, img.height, ksize, block_size, runs);
                }

                std::cout << "Input:  " << in_path << " (" << img.width << "x" << img.height << ")\n"
                          << "Mode:   " << mode << " | ksize=" << ksize
                          << " | block=" << block_size << "x" << block_size
                          << " | runs=" << runs << " (+1 warmup)\n"
                          << std::fixed << std::setprecision(3)
                          << "Timing (GPU kernel): blur=" << timing.blur_kernel_ms
                          << " ms, sobel=" << timing.sobel_kernel_ms
                          << " ms, total=" << timing.total_kernel_ms
                          << " ms (std=" << timing.total_kernel_std_ms << " ms)\n"
                          << "Timing (GPU e2e):    " << timing.end_to_end_ms
                          << " ms (std=" << timing.end_to_end_std_ms
                          << " ms; h2d=" << timing.h2d_ms << " ms, d2h=" << timing.d2h_ms << " ms)\n";
            }

            if (verify) {
                NVTX_RANGE("Verify_CPU_Ref");
                std::vector<unsigned char> cpu_blur(n, 0);
                std::vector<unsigned char> cpu_edges(n, 0);
                if (mode == "separable") {
                    gaussian_blur_separable_cpu(img.data.data(), cpu_blur.data(), img.width, img.height, ksize);
                } else {
                    gaussian_blur_cpu(img.data.data(), cpu_blur.data(), img.width, img.height, ksize);
                }
                sobel_cpu(cpu_blur.data(), cpu_edges.data(), img.width, img.height);

                const VerifyResult blur_res = compare_images(cpu_blur.data(), blurred.data(), n);
                const VerifyResult edges_res = compare_images(cpu_edges.data(), edges.data(), n);
                print_verify_result("blur", blur_res);
                print_verify_result("edges", edges_res);

                if (!blur_res.passed() || !edges_res.passed()) {
                    exit_code = 1;
                }

                if (mode == "separable") {
                    std::vector<unsigned char> cpu_blur_2d(n, 0);
                    gaussian_blur_cpu(img.data.data(), cpu_blur_2d.data(), img.width, img.height, ksize);
                    const VerifyResult vs_2d = compare_images(cpu_blur_2d.data(), blurred.data(), n);
                    print_verify_result("blur_vs_2d", vs_2d);
                    if (!vs_2d.passed()) {
                        exit_code = 1;
                    }
                }

                if (mode == "stage3") {
                    std::vector<unsigned char> cpu_thresh(n, 0);
                    threshold_cpu(cpu_edges.data(), cpu_thresh.data(), img.width, img.height, thresh);
                    const VerifyResult thresh_res = compare_images(cpu_thresh.data(), threshed.data(), n);
                    print_verify_result("thresh", thresh_res);
                    if (!thresh_res.passed()) {
                        exit_code = 1;
                    }
                }
            }
#endif
        }

        const std::string blur_path = out_prefix + "_blur.pgm";
        const std::string edges_path = out_prefix + "_edges.pgm";
        const std::string thresh_path = out_prefix + "_thresh.pgm";
        {
            NVTX_RANGE("IO_WritePGM");
            write_pgm(blur_path, img.width, img.height, blurred);
            write_pgm(edges_path, img.width, img.height, edges);
            if (mode == "stage3" && !threshed.empty()) {
                write_pgm(thresh_path, img.width, img.height, threshed);
            }
        }
        std::cout << "Output: " << blur_path << ", " << edges_path;
        if (mode == "stage3" && !threshed.empty()) {
            std::cout << ", " << thresh_path;
        }
        std::cout << "\n";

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
