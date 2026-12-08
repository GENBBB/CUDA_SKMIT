#include <chrono>
#include <cstdio>
#include <cstdlib>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "decomp.h"
#include "geometry.h"
#include "solver.h"

namespace {

const double A1 = 0.9, B1 = 3.1, A2 = -1.65, B2 = 1.65;

#if defined(USE_MPI) && defined(_OPENMP)
const char *BUILD = "hybrid";
#elif defined(USE_MPI)
const char *BUILD = "mpi";
#elif defined(_OPENMP)
const char *BUILD = "omp";
#else
const char *BUILD = "seq";
#endif

double now()
{
#ifdef USE_MPI
    return MPI_Wtime();
#else
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

void pack_block(const Grid &g, const Field &w, Field &buf)
{
    buf.resize((std::size_t)g.nx * g.ny);
    for (int li = 1; li <= g.nx; ++li)
        for (int lj = 1; lj <= g.ny; ++lj) buf[(li - 1) * g.ny + lj - 1] = w[g.idx(li, lj)];
}

void place_block(const Grid &g, const int hdr[4], const Field &buf, Field &full)
{
    for (int a = 0; a < hdr[2]; ++a)
        for (int b = 0; b < hdr[3]; ++b)
            full[(std::size_t)(hdr[0] + a) * (g.N + 1) + hdr[1] + b] = buf[a * hdr[3] + b];
}

void gather_solution(const Grid &g, int rank, int size, const Field &w, Field &full)
{
    Field buf;
    pack_block(g, w, buf);
    int hdr[4] = {g.i0, g.j0, g.nx, g.ny};
#ifdef USE_MPI
    if (rank != 0) {
        MPI_Send(hdr, 4, MPI_INT, 0, 10, g.comm);
        MPI_Send(&buf[0], (int)buf.size(), MPI_DOUBLE, 0, 11, g.comm);
        return;
    }
#endif
    full.assign((std::size_t)(g.M + 1) * (g.N + 1), 0.0);
    for (int i = 0; i <= g.M; ++i)
        for (int j = 0; j <= g.N; ++j)
            if (i == 0 || i == g.M || j == 0 || j == g.N)
                full[(std::size_t)i * (g.N + 1) + j] = phi(g.A1 + i * g.h1, g.A2 + j * g.h2);
    place_block(g, hdr, buf, full);
#ifdef USE_MPI
    for (int r = 1; r < size; ++r) {
        MPI_Recv(hdr, 4, MPI_INT, r, 10, g.comm, MPI_STATUS_IGNORE);
        buf.resize((std::size_t)hdr[2] * hdr[3]);
        MPI_Recv(&buf[0], (int)buf.size(), MPI_DOUBLE, r, 11, g.comm, MPI_STATUS_IGNORE);
        place_block(g, hdr, buf, full);
    }
#else
    (void)rank;
    (void)size;
#endif
}

bool write_solution(const char *path, const Grid &g, const Field &full)
{
    FILE *f = std::fopen(path, "wb");
    if (!f) return false;
    int mn[2] = {g.M, g.N};
    double box[4] = {g.A1, g.B1, g.A2, g.B2};
    std::fwrite(mn, sizeof(int), 2, f);
    std::fwrite(box, sizeof(double), 4, f);
    std::fwrite(&full[0], sizeof(double), full.size(), f);
    std::fclose(f);
    return true;
}

void finish()
{
#ifdef USE_MPI
    MPI_Finalize();
#endif
}

}

int main(int argc, char **argv)
{
    int rank = 0, size = 1;
#ifdef USE_MPI
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (provided < MPI_THREAD_FUNNELED && rank == 0)
        std::fprintf(stderr, "warning: MPI thread support %d < MPI_THREAD_FUNNELED\n", provided);
#endif
    if (argc < 3) {
        if (rank == 0) std::fprintf(stderr, "usage: %s M N [delta] [solution.bin]\n", argv[0]);
        finish();
        return 1;
    }
    Problem pb;
    Grid &g = pb.g;
    g.M = std::atoi(argv[1]);
    g.N = std::atoi(argv[2]);
    double delta = argc > 3 ? std::atof(argv[3]) : 1e-6;
    const char *out = argc > 4 ? argv[4] : 0;

    g.A1 = A1; g.B1 = B1; g.A2 = A2; g.B2 = B2;
    g.h1 = (B1 - A1) / g.M;
    g.h2 = (B2 - A2) / g.N;

    int Px, Py;
    if (!choose_split(size, g.M - 1, g.N - 1, Px, Py)) {
        if (rank == 0) std::fprintf(stderr, "no valid %d-domain split for %dx%d\n", size, g.M, g.N);
        finish();
        return 1;
    }
    int cx = 0, cy = 0;
#ifdef USE_MPI
    int dims[2] = {Px, Py}, periods[2] = {0, 0}, coords[2];
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &g.comm);
    MPI_Cart_coords(g.comm, rank, 2, coords);
    cx = coords[0];
    cy = coords[1];
    MPI_Cart_shift(g.comm, 0, 1, &g.nb_xm, &g.nb_xp);
    MPI_Cart_shift(g.comm, 1, 1, &g.nb_ym, &g.nb_yp);
#endif
    block_range(g.M - 1, Px, cx, g.i0, g.nx);
    block_range(g.N - 1, Py, cy, g.j0, g.ny);
    g.i0 += 1;
    g.j0 += 1;

#ifdef USE_MPI
    MPI_Barrier(g.comm);
#endif
    double t0 = now();
    setup_problem(pb);
    Field w(g.size(), 0.0);
    CGResult res = solve_cg(pb, delta, w);
    double t = now() - t0;
#ifdef USE_MPI
    double tmax;
    MPI_Reduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, g.comm);
    t = tmax;
#endif

    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    if (rank == 0)
        std::printf("build=%s M=%d N=%d procs=%d split=%dx%d threads=%d delta=%g iters=%d restarts=%d "
                    "converged=%d diff=%.3e J=%.10e time=%.4f\n",
                    BUILD, g.M, g.N, size, Px, Py, threads, delta, res.iters, res.restarts,
                    (int)res.converged, res.diff, res.J, t);
    int rc = 0;
    if (out) {
        Field full;
        gather_solution(g, rank, size, w, full);
        if (rank == 0 && !write_solution(out, g, full)) {
            std::fprintf(stderr, "cannot write %s\n", out);
            rc = 1;
        }
    }
    finish();
    return rc;
}
