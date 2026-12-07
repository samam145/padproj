NVCC = nvcc
ARCH = sm_75
NVCCFLAGS = -O2 -std=c++17 -arch=$(ARCH) --fmad=false -Xcompiler -Wall,-Wextra

TARGET = pipeline
SRCS = src/main.cu src/cpu_ref.cpp src/gpu_naive.cu src/gpu_tiled.cu
CPU_SRCS = src/main.cu src/cpu_ref.cpp
HDRS = src/io_pgm.h src/cpu_ref.h src/gpu_naive.h src/gpu_tiled.h src/cuda_utils.h src/timing.h src/verify.h

.PHONY: all clean bench cpu-msvc

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(NVCC) $(NVCCFLAGS) $(SRCS) -o $(TARGET)

# Windows CPU-only fallback build using MSVC (run from x64 Native Tools / vcvars64):
#   nmake /NOLOGO cpu-msvc
cpu-msvc: $(CPU_SRCS) $(HDRS)
	cl /nologo /O2 /W4 /WX /EHsc /std:c++17 /DCPU_ONLY /Tp src/main.cu src/cpu_ref.cpp /Fe:pipeline.exe

bench: $(TARGET)
	./$(TARGET) --in images/in/natural_1024.pgm --ksize 5 --mode cpu --out-prefix images/out/bench_cpu --runs 10
	./$(TARGET) --in images/in/natural_1024.pgm --ksize 5 --mode naive --block 16 --verify --out-prefix images/out/bench_naive --runs 10
	./$(TARGET) --in images/in/natural_1024.pgm --ksize 5 --mode tiled --block 16 --verify --out-prefix images/out/bench_tiled --runs 10

clean:
	rm -f $(TARGET) $(TARGET).exe *.obj *.o
