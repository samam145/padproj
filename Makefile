NVCC = nvcc
ARCH = sm_75
NVCCFLAGS = -O2 -std=c++17 -arch=$(ARCH) --fmad=false -DCUDA_ARCH_NAME=$(ARCH) -Xcompiler -Wall,-Wextra

TARGET = pipeline
SRCS = src/main.cu src/cpu_ref.cpp src/gpu_naive.cu src/gpu_tiled.cu src/gpu_stage3.cu src/gpu_separable.cu src/gpu_streams.cu
CPU_SRCS = src/main.cu src/cpu_ref.cpp
HDRS = src/io_pgm.h src/cpu_ref.h src/gpu_naive.h src/gpu_tiled.h src/gpu_stage3.h src/gpu_separable.h src/gpu_streams.h src/cuda_utils.h src/nvtx_utils.h src/timing.h src/verify.h

.PHONY: all clean bench bench_ext ptxas profile cpu-msvc

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(NVCC) $(NVCCFLAGS) $(SRCS) -o $(TARGET) -ldl

ptxas: $(SRCS) $(HDRS)
	$(NVCC) $(NVCCFLAGS) --ptxas-options=-v $(SRCS) -o $(TARGET) -ldl

profile: $(TARGET)
	bash tools/profile_colab.sh

# Windows CPU-only fallback build using MSVC (run from x64 Native Tools / vcvars64):
#   nmake /NOLOGO cpu-msvc
cpu-msvc: $(CPU_SRCS) $(HDRS)
	cl /nologo /O2 /W4 /WX /EHsc /std:c++17 /DCPU_ONLY /Tp src/main.cu src/cpu_ref.cpp /Fe:pipeline.exe

bench: $(TARGET)
	./$(TARGET) --mode bench --runs 10

bench_ext: $(TARGET)
	./$(TARGET) --mode bench_ext --runs 10

clean:
	rm -f $(TARGET) $(TARGET).exe *.obj *.o
