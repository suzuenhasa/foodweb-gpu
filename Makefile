NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_75
NVCCFLAGS = -O3 -arch=$(ARCH) -Xcompiler -Wall,-Wextra,-fopenmp

all: foodweb_gpu

foodweb_gpu: foodweb_gpu.cu
	$(NVCC) $(NVCCFLAGS) foodweb_gpu.cu -o foodweb_gpu

clean:
	rm -f foodweb_gpu *.bin
