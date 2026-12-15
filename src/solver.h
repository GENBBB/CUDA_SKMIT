#ifndef SOLVER_H
#define SOLVER_H

#include "grid.h"

enum Phase {
    allocation, coefficients, restart, apply, step, direction, rollback,
    reduction, pack_halo, unpack_halo, upload, download, halo_mpi, allreduce,
    halo_wait, phase_count
};

struct Timings {
    double seconds[phase_count] = {};
};

struct CGResult {
    long long iters;
    int restarts;
    double diff;
    double J;
    bool converged;
    bool iteration_limit_reached;
};

void select_cuda_device(MPI_Comm comm);
CGResult solve_cg(const Grid &g, double delta, int iteration_limit, Field *solution, Timings &timings,
                  bool overlap);

#endif
