#ifndef GRID_H
#define GRID_H

#include <cstddef>
#include <vector>
#include <mpi.h>

struct Grid {
    int M, N;
    double A1, B1, A2, B2;
    double h1, h2;
    int i0, j0;
    int nx, ny;
    MPI_Comm comm;
    int nb_xm, nb_xp, nb_ym, nb_yp;

    std::size_t size() const { return std::size_t(nx + 2) * (ny + 2); }
    std::size_t idx(int li, int lj) const { return std::size_t(li) * (ny + 2) + lj; }
};

typedef std::vector<double> Field;

#endif
