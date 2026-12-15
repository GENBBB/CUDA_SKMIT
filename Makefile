CXX ?= g++
CXXFLAGS ?= -O3 -std=c++11 -Wall -Wextra

BIN = bin/poisson_seq
SRC = src/main.cpp src/solver.cpp src/geometry.cpp src/decomp.cpp
HDR = $(wildcard src/*.h)

all: seq

seq: $(BIN)

$(BIN): $(SRC) $(HDR) Makefile
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -Wno-unknown-pragmas -o $@ $(SRC) -lm

clean:
	rm -f bin/poisson_seq

.PHONY: all seq clean
