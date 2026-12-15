#include "solver.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "geometry.h"

namespace {

class PhaseTimer {
public:
    PhaseTimer(CpuTimings *timings, CpuPhase phase)
        : timings(timings), phase(phase), start(timings ? wall_seconds() : 0.0) {}

    ~PhaseTimer()
    {
        if (timings) timings->seconds[phase] += wall_seconds() - start;
    }

private:
    CpuTimings *timings;
    CpuPhase phase;
    double start;
};

const double J_NOISE = 1e-13;

double global_sum(const Grid &g, double s, CpuTimings *timings)
{
#ifdef USE_MPI
    PhaseTimer timer(timings, allreduce);
    double t;
    MPI_Allreduce(&s, &t, 1, MPI_DOUBLE, MPI_SUM, g.comm);
    return t;
#else
    (void)g;
    (void)timings;
    return s;
#endif
}

double dot(const Grid &g, const Field &u, const Field &v, CpuTimings *timings)
{
    double s = 0.0;
    const double cell = g.h1 * g.h2;
    {
        PhaseTimer timer(timings, dot_product);
#pragma omp parallel for reduction(+ : s)
        for (int li = 1; li <= g.nx; ++li)
            for (int lj = 1; lj <= g.ny; ++lj) {
                int k = g.idx(li, lj);
                s += (cell * u[k]) * v[k];
            }
    }
    return global_sum(g, s, timings);
}

double dot_sum(const Grid &g, const Field &a, const Field &b, const Field &c, CpuTimings *timings)
{
    double s = 0.0;
    const double cell = g.h1 * g.h2;
    {
        PhaseTimer timer(timings, functional);
#pragma omp parallel for reduction(+ : s)
        for (int li = 1; li <= g.nx; ++li)
            for (int lj = 1; lj <= g.ny; ++lj) {
                int k = g.idx(li, lj);
                s += (cell * c[k]) * (a[k] + b[k]);
            }
    }
    return global_sum(g, s, timings);
}

class Halo {
public:
    explicit Halo(const Grid &g) : i_begin(1), i_end(g.nx + 1), j_begin(1), j_end(g.ny + 1)
    {
#ifdef USE_MPI
        i_begin += g.nb_xm != MPI_PROC_NULL;
        i_end = std::max(i_begin, i_end - (g.nb_xp != MPI_PROC_NULL));
        j_begin += g.nb_ym != MPI_PROC_NULL;
        j_end = std::max(j_begin, j_end - (g.nb_yp != MPI_PROC_NULL));
        if (g.nb_ym != MPI_PROC_NULL || g.nb_yp != MPI_PROC_NULL) {
            MPI_Type_vector(g.nx, 1, g.ny + 2, MPI_DOUBLE, &column);
            MPI_Type_commit(&column);
        }
#endif
    }

    ~Halo()
    {
#ifdef USE_MPI
        if (column != MPI_DATATYPE_NULL) MPI_Type_free(&column);
#endif
    }

#ifdef USE_MPI
    void start(const Grid &g, Field &u, CpuTimings *timings)
    {
        PhaseTimer timer(timings, halo_total);
        const int nx = g.nx, ny = g.ny;
        const int peers[] = {g.nb_xm, g.nb_xp, g.nb_ym, g.nb_yp};
        const int send[] = {g.idx(1, 1), g.idx(nx, 1), g.idx(1, 1), g.idx(1, ny)};
        const int recv[] = {g.idx(0, 1), g.idx(nx + 1, 1), g.idx(1, 0), g.idx(1, ny + 1)};
        const int counts[] = {ny, ny, 1, 1};
        const MPI_Datatype types[] = {MPI_DOUBLE, MPI_DOUBLE, column, column};
        PhaseTimer mpi_timer(timings, halo_mpi);
        for (int face = 0; face < 4; ++face)
            if (peers[face] != MPI_PROC_NULL)
                MPI_Irecv(&u[recv[face]], counts[face], types[face], peers[face], face ^ 1,
                          g.comm, &requests[pending++]);
        for (int face = 0; face < 4; ++face)
            if (peers[face] != MPI_PROC_NULL)
                MPI_Isend(&u[send[face]], counts[face], types[face], peers[face], face,
                          g.comm, &requests[pending++]);
    }

    void wait(CpuTimings *timings)
    {
        PhaseTimer timer(timings, halo_total);
        PhaseTimer mpi_timer(timings, halo_mpi);
        {
            PhaseTimer wait_timer(timings, halo_wait);
            MPI_Waitall(pending, requests, MPI_STATUSES_IGNORE);
        }
        pending = 0;
    }
#else
    void start(const Grid &, Field &, CpuTimings *) {}
    void wait(CpuTimings *) {}
#endif

    int i_begin, i_end, j_begin, j_end;

private:
#ifdef USE_MPI
    MPI_Datatype column = MPI_DATATYPE_NULL;
    MPI_Request requests[8];
    int pending = 0;
#endif
};

template <bool accumulate>
double apply_A(const Problem &pb, Field &p, Field &Ap, Halo &halo, CpuTimings *timings)
{
    const Grid &g = pb.g;
    const double c1 = 1.0 / (g.h1 * g.h1), c2 = 1.0 / (g.h2 * g.h2);
    const double cell = g.h1 * g.h2;
    const int stride = g.ny + 2;
    const auto apply_row = [&](int li, int j_begin, int j_end) {
        double sum = 0.0;
        for (int lj = j_begin; lj < j_end; ++lj) {
            const int k = g.idx(li, lj);
            const double ap = c1 * (2.0 * p[k] - p[k - stride] - p[k + stride]) +
                              c2 * (2.0 * p[k] - p[k - 1] - p[k + 1]) + pb.Q[k] * p[k];
            Ap[k] = ap;
            if (accumulate) sum += (cell * p[k]) * ap;
        }
        return sum;
    };

    const bool has_neighbors = halo.i_begin != 1 || halo.i_end != g.nx + 1 ||
                               halo.j_begin != 1 || halo.j_end != g.ny + 1;
    double s = 0.0;
    if (has_neighbors) {
        halo.start(g, p, timings);
        if (!pb.overlap) halo.wait(timings);
    }
    if (halo.i_begin < halo.i_end && halo.j_begin < halo.j_end) {
        PhaseTimer timer(timings, apply_operator);
#pragma omp parallel for reduction(+ : s)
        for (int li = halo.i_begin; li < halo.i_end; ++li)
            s += apply_row(li, halo.j_begin, halo.j_end);
    }
    if (has_neighbors) {
        if (pb.overlap) halo.wait(timings);
        PhaseTimer timer(timings, apply_operator);
#pragma omp parallel for reduction(+ : s)
        for (int li = 1; li <= g.nx; ++li) {
            if (li < halo.i_begin || li >= halo.i_end) {
                s += apply_row(li, 1, g.ny + 1);
            } else {
                s += apply_row(li, 1, halo.j_begin);
                s += apply_row(li, halo.j_end, g.ny + 1);
            }
        }
    }
    return s;
}

void residual(const Problem &pb, Field &w, Field &r, Halo &halo, CpuTimings *timings)
{
    apply_A<false>(pb, w, r, halo, timings);
    PhaseTimer timer(timings, residual_update);
    const Grid &g = pb.g;
#pragma omp parallel for
    for (int li = 1; li <= g.nx; ++li)
        for (int lj = 1; lj <= g.ny; ++lj) {
            int k = g.idx(li, lj);
            r[k] = pb.B[k] - r[k];
        }
}

void precond(const Problem &pb, const Field &r, Field &z, CpuTimings *timings)
{
    PhaseTimer timer(timings, preconditioner);
    const Grid &g = pb.g;
#pragma omp parallel for
    for (int li = 1; li <= g.nx; ++li)
        for (int lj = 1; lj <= g.ny; ++lj) {
            int k = g.idx(li, lj);
            z[k] = pb.Dinv[k] * r[k];
        }
}

void axpy(const Grid &g, double a, const Field &x, Field &y, CpuTimings *timings)
{
    PhaseTimer timer(timings, vector_update);
#pragma omp parallel for
    for (int li = 1; li <= g.nx; ++li)
        for (int lj = 1; lj <= g.ny; ++lj) {
            int k = g.idx(li, lj);
            y[k] += a * x[k];
        }
}

void xpby(const Grid &g, const Field &z, double b, Field &p, CpuTimings *timings)
{
    PhaseTimer timer(timings, direction_update);
#pragma omp parallel for
    for (int li = 1; li <= g.nx; ++li)
        for (int lj = 1; lj <= g.ny; ++lj) {
            int k = g.idx(li, lj);
            p[k] = z[k] + b * p[k];
        }
}

}

void setup_problem(Problem &pb, CpuTimings *timings)
{
    Grid &g = pb.g;
    double h = std::max(g.h1, g.h2);
    pb.eps2 = h * h * h * h;
    {
        PhaseTimer timer(timings, allocation);
        pb.Q.assign(g.size(), 0.0);
        pb.B.assign(g.size(), 0.0);
        pb.Dinv.assign(g.size(), 0.0);
    }

    PhaseTimer timer(timings, coefficients);
    double c1 = 1.0 / (g.h1 * g.h1), c2 = 1.0 / (g.h2 * g.h2), cell = g.h1 * g.h2;
#pragma omp parallel for
    for (int li = 1; li <= g.nx; ++li)
        for (int lj = 1; lj <= g.ny; ++lj) {
            int k = g.idx(li, lj);
            double x = g.x(li), y = g.y(lj);
            double S = cell_area(x - 0.5 * g.h1, x + 0.5 * g.h1, y - 0.5 * g.h2, y + 0.5 * g.h2);
            double frac = std::min(1.0, S / cell);
            double F = frac * f_rhs(x, y);
            double Q = (1.0 - frac) / pb.eps2;
            double b = F + Q * phi(x, y);
            if (g.gi(li) == 1) b += c1 * phi(g.A1, y);
            if (g.gi(li) == g.M - 1) b += c1 * phi(g.B1, y);
            if (g.gj(lj) == 1) b += c2 * phi(x, g.A2);
            if (g.gj(lj) == g.N - 1) b += c2 * phi(x, g.B2);
            pb.Q[k] = Q;
            pb.B[k] = b;
            pb.Dinv[k] = 1.0 / (2.0 * c1 + 2.0 * c2 + Q);
        }
}

CGResult solve_cg(const Problem &pb, double delta, Field &w, int iteration_limit, CpuTimings *timings)
{
    const Grid &g = pb.g;
    Halo halo(g);
    const double alloc_start = timings ? wall_seconds() : 0.0;
    Field r(g.size(), 0.0), z(g.size(), 0.0), p(g.size(), 0.0), Ap(g.size(), 0.0);
    if (timings) timings->seconds[allocation] += wall_seconds() - alloc_start;
    const long natural_limit = (long)(g.M - 1) * (g.N - 1);
    const long max_iters = iteration_limit ? std::min(natural_limit, long(iteration_limit)) : natural_limit;
    int rank = 0;
#ifdef USE_MPI
    if (iteration_limit) MPI_Comm_rank(g.comm, &rank);
#endif

    const double iteration_start = iteration_limit ? wall_seconds() : 0.0;
    CGResult res = {};
    residual(pb, w, r, halo, timings);
    precond(pb, r, z, timings);
    p = z;
    double zr = dot(g, z, r, timings);
    double J = -0.5 * dot_sum(g, pb.B, r, w, timings);
    bool just_restarted = false;

    while (res.iters < max_iters) {
        const double local_pAp = apply_A<true>(pb, p, Ap, halo, timings);
        double alpha = zr / global_sum(g, local_pAp, timings);
        if (iteration_limit && !std::isfinite(alpha)) break;
        axpy(g, alpha, p, w, timings);
        axpy(g, -alpha, Ap, r, timings);
        ++res.iters;
        double J_new = -0.5 * dot_sum(g, pb.B, r, w, timings);
        if (iteration_limit && !std::isfinite(J_new)) break;

        if (J_new > J + J_NOISE * std::fabs(J)) {
            axpy(g, -alpha, p, w, timings);
            ++res.restarts;
            if (just_restarted) break;
            just_restarted = true;
            residual(pb, w, r, halo, timings);
            precond(pb, r, z, timings);
            p = z;
            zr = dot(g, z, r, timings);
            continue;
        }
        just_restarted = false;
        J = J_new;

        res.diff = std::fabs(alpha) * std::sqrt(dot(g, p, p, timings));
        if (iteration_limit && !std::isfinite(res.diff)) break;
        if (iteration_limit && rank == 0 && res.iters % 250 == 0) {
            std::printf("progress iters=%d iteration_seconds=%.2f\n", res.iters, wall_seconds() - iteration_start);
            std::fflush(stdout);
        }
        if (res.diff < delta) {
            res.converged = true;
            break;
        }
        if (res.iters == iteration_limit) {
            res.iteration_limit_reached = true;
            break;
        }
        precond(pb, r, z, timings);
        double zr_new = dot(g, z, r, timings);
        xpby(g, z, zr_new / zr, p, timings);
        zr = zr_new;
    }
    res.J = J;
    return res;
}
