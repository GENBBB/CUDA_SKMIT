#include "solver.h"

#include <algorithm>
#include <cmath>

#include "geometry.h"

namespace {

const double J_NOISE = 1e-13;

double global_sum(const Grid &g, double s)
{
#ifdef USE_MPI
    double t;
    MPI_Allreduce(&s, &t, 1, MPI_DOUBLE, MPI_SUM, g.comm);
    return t;
#else
    (void)g;
    return s;
#endif
}

double dot(const Grid &g, const Field &u, const Field &v)
{
    double s = 0.0;
#pragma omp parallel for reduction(+ : s)
    for (int li = 1; li <= g.nx; ++li)
        for (int lj = 1; lj <= g.ny; ++lj) {
            int k = g.idx(li, lj);
            s += u[k] * v[k];
        }
    return global_sum(g, s * g.h1 * g.h2);
}

double dot_sum(const Grid &g, const Field &a, const Field &b, const Field &c)
{
    double s = 0.0;
#pragma omp parallel for reduction(+ : s)
    for (int li = 1; li <= g.nx; ++li)
        for (int lj = 1; lj <= g.ny; ++lj) {
            int k = g.idx(li, lj);
            s += (a[k] + b[k]) * c[k];
        }
    return global_sum(g, s * g.h1 * g.h2);
}

#ifdef USE_MPI
void exchange(const Grid &g, Field &u)
{
    const int nx = g.nx, ny = g.ny;
    MPI_Sendrecv(&u[g.idx(1, 1)], ny, MPI_DOUBLE, g.nb_xm, 0, &u[g.idx(nx + 1, 1)], ny, MPI_DOUBLE,
                 g.nb_xp, 0, g.comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&u[g.idx(nx, 1)], ny, MPI_DOUBLE, g.nb_xp, 1, &u[g.idx(0, 1)], ny, MPI_DOUBLE,
                 g.nb_xm, 1, g.comm, MPI_STATUS_IGNORE);
    static Field send(0), recv(0);
    send.resize(nx);
    recv.resize(nx);
    for (int li = 1; li <= nx; ++li) send[li - 1] = u[g.idx(li, 1)];
    MPI_Sendrecv(&send[0], nx, MPI_DOUBLE, g.nb_ym, 2, &recv[0], nx, MPI_DOUBLE, g.nb_yp, 2,
                 g.comm, MPI_STATUS_IGNORE);
    if (g.nb_yp != MPI_PROC_NULL)
        for (int li = 1; li <= nx; ++li) u[g.idx(li, ny + 1)] = recv[li - 1];
    for (int li = 1; li <= nx; ++li) send[li - 1] = u[g.idx(li, ny)];
    MPI_Sendrecv(&send[0], nx, MPI_DOUBLE, g.nb_yp, 3, &recv[0], nx, MPI_DOUBLE, g.nb_ym, 3,
                 g.comm, MPI_STATUS_IGNORE);
    if (g.nb_ym != MPI_PROC_NULL)
        for (int li = 1; li <= nx; ++li) u[g.idx(li, 0)] = recv[li - 1];
}
#else
void exchange(const Grid &, Field &) {}
#endif

void apply_A(const Problem &pb, const Field &p, Field &Ap)
{
    const Grid &g = pb.g;
    double c1 = 1.0 / (g.h1 * g.h1), c2 = 1.0 / (g.h2 * g.h2);
    int sx = g.ny + 2;
#pragma omp parallel for
    for (int li = 1; li <= g.nx; ++li)
        for (int lj = 1; lj <= g.ny; ++lj) {
            int k = g.idx(li, lj);
            Ap[k] = c1 * (2.0 * p[k] - p[k - sx] - p[k + sx]) +
                    c2 * (2.0 * p[k] - p[k - 1] - p[k + 1]) + pb.Q[k] * p[k];
        }
}

void residual(const Problem &pb, Field &w, Field &r)
{
    exchange(pb.g, w);
    apply_A(pb, w, r);
    const Grid &g = pb.g;
#pragma omp parallel for
    for (int li = 1; li <= g.nx; ++li)
        for (int lj = 1; lj <= g.ny; ++lj) {
            int k = g.idx(li, lj);
            r[k] = pb.B[k] - r[k];
        }
}

void precond(const Problem &pb, const Field &r, Field &z)
{
    const Grid &g = pb.g;
#pragma omp parallel for
    for (int li = 1; li <= g.nx; ++li)
        for (int lj = 1; lj <= g.ny; ++lj) {
            int k = g.idx(li, lj);
            z[k] = pb.Dinv[k] * r[k];
        }
}

void axpy(const Grid &g, double a, const Field &x, Field &y)
{
#pragma omp parallel for
    for (int li = 1; li <= g.nx; ++li)
        for (int lj = 1; lj <= g.ny; ++lj) {
            int k = g.idx(li, lj);
            y[k] += a * x[k];
        }
}

void xpby(const Grid &g, const Field &z, double b, Field &p)
{
#pragma omp parallel for
    for (int li = 1; li <= g.nx; ++li)
        for (int lj = 1; lj <= g.ny; ++lj) {
            int k = g.idx(li, lj);
            p[k] = z[k] + b * p[k];
        }
}

}

void setup_problem(Problem &pb)
{
    Grid &g = pb.g;
    double h = std::max(g.h1, g.h2);
    pb.eps2 = h * h * h * h;
    pb.Q.assign(g.size(), 0.0);
    pb.B.assign(g.size(), 0.0);
    pb.Dinv.assign(g.size(), 0.0);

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

CGResult solve_cg(const Problem &pb, double delta, Field &w)
{
    const Grid &g = pb.g;
    Field r(g.size(), 0.0), z(g.size(), 0.0), p(g.size(), 0.0), Ap(g.size(), 0.0);
    const long max_iters = (long)(g.M - 1) * (g.N - 1);

    CGResult res = {0, 0, 0.0, 0.0, false};
    residual(pb, w, r);
    precond(pb, r, z);
    p = z;
    double zr = dot(g, z, r);
    double J = -0.5 * dot_sum(g, pb.B, r, w);
    bool just_restarted = false;

    while (res.iters < max_iters) {
        exchange(g, p);
        apply_A(pb, p, Ap);
        double alpha = zr / dot(g, Ap, p);
        axpy(g, alpha, p, w);
        axpy(g, -alpha, Ap, r);
        ++res.iters;
        double J_new = -0.5 * dot_sum(g, pb.B, r, w);

        if (J_new > J + J_NOISE * std::fabs(J)) {
            axpy(g, -alpha, p, w);
            ++res.restarts;
            if (just_restarted) break;
            just_restarted = true;
            residual(pb, w, r);
            precond(pb, r, z);
            p = z;
            zr = dot(g, z, r);
            continue;
        }
        just_restarted = false;
        J = J_new;

        res.diff = std::fabs(alpha) * std::sqrt(dot(g, p, p));
        if (res.diff < delta) {
            res.converged = true;
            break;
        }
        precond(pb, r, z);
        double zr_new = dot(g, z, r);
        xpby(g, z, zr_new / zr, p);
        zr = zr_new;
    }
    res.J = J;
    return res;
}
