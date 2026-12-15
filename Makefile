MPICXX ?= mpicxx
export OMPI_CXX ?= $(CXX)
CXXFLAGS ?= -O3 -std=c++11 -Wall -Wextra

BIN = bin/poisson_hybrid
SRC = src/main.cpp src/solver.cpp src/geometry.cpp src/decomp.cpp
HDR = $(wildcard src/*.h)

all: hybrid

hybrid: $(BIN)

$(BIN): $(SRC) $(HDR) Makefile
	@mkdir -p $(@D)
	$(MPICXX) $(CXXFLAGS) -fopenmp -DUSE_MPI -o $@ $(SRC) -lm

clean:
	rm -f bin/poisson_hybrid

.PHONY: all hybrid clean
