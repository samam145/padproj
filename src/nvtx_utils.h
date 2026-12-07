#ifndef NVTX_UTILS_H
#define NVTX_UTILS_H

#if (defined(__CUDACC__) || defined(USE_CUDA)) && !defined(CPU_ONLY)
#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define PADPROJ_HAS_NVTX 1
#elif __has_include(<nvToolsExt.h>)
#include <nvToolsExt.h>
#define PADPROJ_HAS_NVTX 1
#else
#define PADPROJ_HAS_NVTX 0
#endif
#else
#define PADPROJ_HAS_NVTX 0
#endif
#else
#define PADPROJ_HAS_NVTX 0
#endif

class NvtxRange {
public:
    explicit NvtxRange(const char* name) {
#if PADPROJ_HAS_NVTX
        nvtxRangePushA(name);
#else
        (void)name;
#endif
    }

    ~NvtxRange() {
#if PADPROJ_HAS_NVTX
        nvtxRangePop();
#endif
    }

    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;
};

#define PADPROJ_NVTX_CONCAT_IMPL(a, b) a##b
#define PADPROJ_NVTX_CONCAT(a, b) PADPROJ_NVTX_CONCAT_IMPL(a, b)
#define NVTX_RANGE(name) NvtxRange PADPROJ_NVTX_CONCAT(nvtx_range_, __LINE__)(name)

#endif // NVTX_UTILS_H
