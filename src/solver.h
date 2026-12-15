#ifndef SOLVER_H
#define SOLVER_H

#include <chrono>

#include "grid.h"

struct Problem {
    Grid g;
    bool overlap = true;
    double eps2;
    Field Q;
    Field B;
    Field Dinv;
};

enum CpuPhase {
    allocation, coefficients, dot_product, functional, apply_operator, residual_update,
    preconditioner, vector_update, direction_update, halo_total, halo_mpi, allreduce,
    halo_wait, cpu_phase_count
};

struct CpuTimings {
    double seconds[cpu_phase_count] = {};
};

inline double wall_seconds()
{
    using Clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

void setup_problem(Problem &pb, CpuTimings *timings = nullptr);

struct CGResult {
    int iters;
    int restarts;
    double diff;
    double J;
    bool converged;
    bool iteration_limit_reached;
};

CGResult solve_cg(const Problem &pb, double delta, Field &w, int iteration_limit = 0,
                  CpuTimings *timings = nullptr);

#endif
