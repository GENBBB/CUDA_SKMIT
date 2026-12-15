CXX ?= g++
CXXFLAGS ?= -O3 -std=c++11 -Wall -Wextra

BIN = bin/poisson_omp
SRC = src/main.cpp src/solver.cpp src/geometry.cpp src/decomp.cpp
HDR = $(wildcard src/*.h)

all: omp

omp: $(BIN)

$(BIN): $(SRC) $(HDR) Makefile
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -fopenmp -o $@ $(SRC) -lm

clean:
	rm -f bin/poisson_omp

.PHONY: all omp clean
