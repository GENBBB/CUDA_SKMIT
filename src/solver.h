#ifndef SOLVER_H
#define SOLVER_H

#include "grid.h"

struct Problem {
    Grid g;
    double eps2;
    Field Q;
    Field B;
    Field Dinv;
};

void setup_problem(Problem &pb);

struct CGResult {
    int iters;
    int restarts;
    double diff;
    double J;
    bool converged;
};

CGResult solve_cg(const Problem &pb, double delta, Field &w);

#endif
