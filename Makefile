# Makefile for CUDA Poisson Solver Project

# Compiler
NVCC := nvcc
#GCC := gcc

# Flags
NVCCFLAGS := -O3 -arch=sm_86 -std=c++17 --prec-div=true --prec-sqrt=true -fmad=false --extended-lambda
#GCCFLAGS := -O3 -lm -m64

# Executable name
TARGET := track

# Source files
CUDA_SRC := main.cu distribute.cu integrator.cu poisson.cu fields.cu particles.cu #field_functions.cu
#C_SRC := rng.c

# Object files
CUDA_OBJ := $(CUDA_SRC:.cu=.o)
C_OBJ := $(C_SRC:.c=.o)
OBJ := $(CUDA_OBJ) $(C_OBJ)

# Default target
all: $(TARGET)

# Linking
$(TARGET): $(OBJ)
	$(NVCC) $(NVCCFLAGS) -o $@ $^

# Compiling each .cu file to .o
%.o: %.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

%.o: %.c
	$(GCC) $(GCCFLAGS) -c $< -o $@

# Clean rule
clean:
	del /Q *.o *.exe *.lib *.exp 2>nul || rm -f *.o *.exe *.exp *.lib $(TARGET)
#	del /Q *.o *.exe 2>nul || rm -f *.o $(TARGET)
# ---- standalone host-side validation tools (no CUDA needed) ----
tools: test_pusher solenoid_scan

test_pusher: tests/test_pusher.cpp
	g++ -O2 -std=c++17 -I. $< -o $@

solenoid_scan: tests/solenoid_scan.cpp
	g++ -O2 -std=c++17 -I. $< -o $@

# ---- CPU vs GPU scaling study of the field solver ----
poisson_bench: bench/poisson_bench.cu
	$(NVCC) -O3 -arch=sm_86 -std=c++17 -Xcompiler -fopenmp $< -o $@
