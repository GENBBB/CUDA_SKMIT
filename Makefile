CXX      ?= g++
MPICXX   ?= mpicxx
export OMPI_CXX ?= $(CXX)
CXXFLAGS ?= -O3 -std=c++11 -Wall -Wextra

SRC = src/main.cpp src/solver.cpp src/geometry.cpp src/decomp.cpp
HDR = $(wildcard src/*.h)

all: seq omp mpi hybrid split_check where

seq: bin/poisson_seq
omp: bin/poisson_omp
mpi: bin/poisson_mpi
hybrid: bin/poisson_hybrid
split_check: bin/split_check
where: bin/where_omp bin/where_mpi bin/where_hybrid

bin/poisson_seq: $(SRC) $(HDR)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -Wno-unknown-pragmas -o $@ $(SRC) -lm

bin/poisson_omp: $(SRC) $(HDR)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -fopenmp -o $@ $(SRC) -lm

bin/poisson_mpi: $(SRC) $(HDR)
	@mkdir -p bin
	$(MPICXX) $(CXXFLAGS) -Wno-unknown-pragmas -DUSE_MPI -o $@ $(SRC) -lm

bin/poisson_hybrid: $(SRC) $(HDR)
	@mkdir -p bin
	$(MPICXX) $(CXXFLAGS) -fopenmp -DUSE_MPI -o $@ $(SRC) -lm

bin/split_check: src/split_check.cpp src/decomp.cpp src/decomp.h
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -o $@ src/split_check.cpp src/decomp.cpp

bin/where_omp: src/where.cpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -fopenmp -o $@ src/where.cpp

bin/where_mpi: src/where.cpp
	@mkdir -p bin
	$(MPICXX) $(CXXFLAGS) -Wno-unknown-pragmas -DUSE_MPI -o $@ src/where.cpp

bin/where_hybrid: src/where.cpp
	@mkdir -p bin
	$(MPICXX) $(CXXFLAGS) -fopenmp -DUSE_MPI -o $@ src/where.cpp

clean:
	rm -rf bin

.PHONY: all seq omp mpi hybrid split_check where clean
