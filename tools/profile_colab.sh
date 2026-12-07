#!/usr/bin/env bash
set -euo pipefail

ARCH="${ARCH:-sm_75}"
IMG="${IMG:-images/in/natural_2048.pgm}"
KSIZE="${KSIZE:-5}"
BLOCK="${BLOCK:-16}"
RUNS="${RUNS:-10}"

mkdir -p profiling/screenshots images/out

echo "=== [1/5] Building with --ptxas-options=-v (register & shared/const mem stats) ==="
nvcc -O2 -std=c++17 -arch="${ARCH}" --fmad=false \
    -DCUDA_ARCH_NAME="${ARCH}" \
    --ptxas-options=-v \
    -Xcompiler -Wall,-Wextra \
    src/main.cu src/cpu_ref.cpp src/gpu_naive.cu src/gpu_tiled.cu \
    -o pipeline -ldl 2>&1 | tee profiling/ptxas_report.txt

echo ""
echo "=== [2/5] Running --mode profile (device specs & theoretical occupancy) ==="
./pipeline --mode profile

echo ""
echo "=== [3/5] Running Nsight Systems (nsys) on naive and tiled (2048x2048, ksize=${KSIZE}) ==="
if command -v nsys >/dev/null 2>&1; then
    nsys profile --force-overwrite=true -o profiling/naive --trace=cuda,nvtx,osrt \
        ./pipeline --in "${IMG}" --ksize "${KSIZE}" --mode naive --block "${BLOCK}" --runs "${RUNS}" \
        --out-prefix images/out/prof_naive

    nsys profile --force-overwrite=true -o profiling/tiled --trace=cuda,nvtx,osrt \
        ./pipeline --in "${IMG}" --ksize "${KSIZE}" --mode tiled --block "${BLOCK}" --runs "${RUNS}" \
        --out-prefix images/out/prof_tiled

    echo "--- Exporting nsys stats tables ---"
    nsys stats --force-export=true \
        --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum,nvtx_sum \
        profiling/naive.nsys-rep | tee profiling/naive_stats.txt

    nsys stats --force-export=true \
        --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum,nvtx_sum \
        profiling/tiled.nsys-rep | tee profiling/tiled_stats.txt
else
    echo "WARNING: nsys not found on PATH; skipping Nsight Systems capture." | tee profiling/naive_stats.txt profiling/tiled_stats.txt
fi

echo ""
echo "=== [4/5] Attempting Nsight Compute (ncu) on tiled blur (graceful fallback on Colab) ==="
if command -v ncu >/dev/null 2>&1; then
    {
        echo "Command: ncu --set full --kernel-name regex:blur_tiled --launch-count 1 ./pipeline --in ${IMG} --ksize ${KSIZE} --mode tiled --block ${BLOCK} --runs 1 --out-prefix images/out/prof_ncu"
        ncu --set full --kernel-name regex:blur_tiled --launch-count 1 \
            ./pipeline --in "${IMG}" --ksize "${KSIZE}" --mode tiled --block "${BLOCK}" --runs 1 \
            --out-prefix images/out/prof_ncu 2>&1 || true
    } | tee profiling/ncu_report.txt

    if grep -q "ERR_NVGPUCTRPERM" profiling/ncu_report.txt; then
        echo ""
        echo "NOTE: ncu hardware counters are restricted in this VM (ERR_NVGPUCTRPERM)."
        echo "      Use profiling/ptxas_report.txt, profiling/occupancy_report.txt, profiling/*_stats.txt,"
        echo "      and profiling/bandwidth_roofline_summary.txt for complete profiling evidence."
    fi
else
    echo "NOTE: ncu not found on PATH; using ptxas + occupancy + bandwidth/roofline analysis." | tee profiling/ncu_report.txt
fi

echo ""
echo "=== [5/5] Computing effective bandwidth, arithmetic intensity, and timeline chart ==="
python3 tools/analyze_profile.py

echo ""
echo "=== Step 05 profiling complete. Generated artifacts: ==="
ls -lh profiling/ profiling/screenshots/
