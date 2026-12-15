#ifndef GRID_H
#define GRID_H

#include <cstddef>
#include <vector>
#ifdef USE_MPI
#include <mpi.h>
#endif

struct Grid {
    int M, N;
    double A1, B1, A2, B2;
    double h1, h2;
    int i0, j0;
    int nx, ny;
#ifdef USE_MPI
    MPI_Comm comm;
    int nb_xm, nb_xp, nb_ym, nb_yp;
#endif

    std::size_t size() const { return (std::size_t)(nx + 2) * (ny + 2); }
    int idx(int li, int lj) const { return li * (ny + 2) + lj; }
    int gi(int li) const { return i0 + li - 1; }
    int gj(int lj) const { return j0 + lj - 1; }
    double x(int li) const { return A1 + gi(li) * h1; }
    double y(int lj) const { return A2 + gj(lj) * h2; }
};

typedef std::vector<double> Field;

#endif
