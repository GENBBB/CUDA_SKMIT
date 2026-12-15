NVCC      ?= nvcc
ARCH      ?= sm_60
HOST_COMP ?= mpicc
NVCCFLAGS ?= -O3 -std=c++11 --fmad=false

BIN = bin/$(ARCH)/poisson_cuda
SRC = src/main.cpp src/decomp.cpp src/solver.cu
HDR = $(wildcard src/*.h)

all: $(BIN)

$(BIN): $(SRC) $(HDR) Makefile
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) -ccbin=$(HOST_COMP) \
		-DOMPI_SKIP_MPICXX=1 -DMPICH_SKIP_MPICXX=1 -o $@ $(SRC) -lstdc++ -lm

clean:
	rm -f bin/$(ARCH)/poisson_cuda

.PHONY: all clean
