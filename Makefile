# Build for the GPU PIC code. Sources in src/, objects in build/, binary ./track.

NVCC      := nvcc
NVCCFLAGS := -O3 -arch=sm_86 -std=c++17 --prec-div=true --prec-sqrt=true -fmad=false --extended-lambda

SRC_DIR   := src
BUILD_DIR := build
TARGET    := track

CUDA_SRC  := main.cu distribute.cu integrator.cu poisson.cu fields.cu particles.cu
CUDA_OBJ  := $(addprefix $(BUILD_DIR)/,$(CUDA_SRC:.cu=.o))
HEADERS   := $(wildcard $(SRC_DIR)/*.h $(SRC_DIR)/*.cuh)

all: $(TARGET)

$(TARGET): $(CUDA_OBJ)
	$(NVCC) $(NVCCFLAGS) -o $@ $^

# every object depends on the headers, so editing constants.h rebuilds everything
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -I$(SRC_DIR) -c $< -o $@

$(BUILD_DIR):
	mkdir -p $@

clean:
	rm -rf $(BUILD_DIR) $(TARGET)

# ---- standalone host-side validation tools (no CUDA needed) ----
tools: test_pusher solenoid_scan

test_pusher: tests/test_pusher.cpp
	g++ -O2 -std=c++17 -I$(SRC_DIR) $< -o $@

solenoid_scan: tests/solenoid_scan.cpp
	g++ -O2 -std=c++17 -I$(SRC_DIR) $< -o $@

# ---- CPU vs GPU scaling study of the field solver ----
poisson_bench: bench/poisson_bench.cu
	$(NVCC) -O3 -arch=sm_86 -std=c++17 -Xcompiler -fopenmp $< -o $@

.PHONY: all clean tools
