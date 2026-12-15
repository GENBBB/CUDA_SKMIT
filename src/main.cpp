#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

bool read_iteration_limit(const char *arg, int &limit)
{
    char *end;
    errno = 0;
    const long value = std::strtol(arg, &end, 10);
    if (errno || end == arg || *end != '\0' || value < 1 || value > INT_MAX) return false;
    limit = int(value);
    return true;
}

void print_result(const Grid &g, int size, int px, int py, int threads, double delta,
                  const CGResult &res, double solve)
{
    std::printf("build=%s M=%d N=%d procs=%d split=%dx%d threads=%d delta=%g iters=%d restarts=%d "
                "converged=%d diff=%.3e J=%.10e time=%.4f",
                BUILD, g.M, g.N, size, px, py, threads, delta, res.iters, res.restarts,
                int(res.converged), res.diff, res.J, solve);
}

#ifdef USE_MPI
bool all_ok(MPI_Comm comm, bool local_ok)
{
    const int local = local_ok;
    int total;
    MPI_Allreduce(&local, &total, 1, MPI_INT, MPI_MIN, comm);
    return total != 0;
}
#endif

bool write_solution(const char *path, const Grid &g, int rank, Field &w)
{
    const int i_begin = g.i0 == 1 ? 0 : 1;
    const int j_begin = g.j0 == 1 ? 0 : 1;
    const int i_end = g.nx + 1 + (g.i0 + g.nx == g.M);
    const int j_end = g.ny + 1 + (g.j0 + g.ny == g.N);
    for (int li = i_begin; li < i_end; ++li) {
        if (j_begin == 0) w[g.idx(li, 0)] = phi(g.x(li), g.y(0));
        if (j_end == g.ny + 2) w[g.idx(li, g.ny + 1)] = phi(g.x(li), g.y(g.ny + 1));
    }
    for (int lj = 1; lj <= g.ny; ++lj) {
        if (i_begin == 0) w[g.idx(0, lj)] = phi(g.x(0), g.y(lj));
        if (i_end == g.nx + 2) w[g.idx(g.nx + 1, lj)] = phi(g.x(g.nx + 1), g.y(lj));
    }

    const int mn[2] = {g.M, g.N};
    const double box[4] = {g.A1, g.B1, g.A2, g.B2};
    constexpr int header_size = sizeof(mn) + sizeof(box);
    unsigned char header[header_size];
    std::memcpy(header, mn, sizeof(mn));
    std::memcpy(header + sizeof(mn), box, sizeof(box));
#ifdef USE_MPI
    MPI_File file;
    if (MPI_File_open(g.comm, path, MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &file) != MPI_SUCCESS)
        return false;

    const int shape[2] = {g.M + 1, g.N + 1};
    const int block[2] = {i_end - i_begin, j_end - j_begin};
    const int start[2] = {g.gi(i_begin), g.gj(j_begin)};
    const MPI_Offset file_size = header_size + MPI_Offset(shape[0]) * shape[1] * MPI_Offset(sizeof(double));
    bool ok = all_ok(g.comm, MPI_File_set_size(file, file_size) == MPI_SUCCESS);
    if (ok) {
        bool header_ok = true;
        if (rank == 0) {
            MPI_Status status;
            int written = 0;
            header_ok = MPI_File_write_at(file, 0, header, header_size, MPI_BYTE, &status) == MPI_SUCCESS &&
                        MPI_Get_count(&status, MPI_BYTE, &written) == MPI_SUCCESS && written == header_size;
        }
        ok = all_ok(g.comm, header_ok);
    }
    if (ok) {
        MPI_Datatype file_block, local_block;
        MPI_Type_create_subarray(2, shape, block, start, MPI_ORDER_C, MPI_DOUBLE, &file_block);
        MPI_Type_vector(block[0], block[1], g.ny + 2, MPI_DOUBLE, &local_block);
        MPI_Type_commit(&file_block);
        MPI_Type_commit(&local_block);
        ok = all_ok(g.comm, MPI_File_set_view(file, header_size, MPI_DOUBLE, file_block,
                                             "native", MPI_INFO_NULL) == MPI_SUCCESS);
        if (ok) {
            MPI_Status status;
            MPI_Count written = 0;
            ok = MPI_File_write_all(file, &w[g.idx(i_begin, j_begin)], 1, local_block, &status) == MPI_SUCCESS &&
                 MPI_Get_elements_x(&status, MPI_DOUBLE, &written) == MPI_SUCCESS &&
                 written == MPI_Count(block[0]) * block[1];
        }
        MPI_Type_free(&local_block);
        MPI_Type_free(&file_block);
    }
    const bool closed = MPI_File_close(&file) == MPI_SUCCESS;
    return all_ok(g.comm, ok && closed);
#else
    (void)rank;
    FILE *f = std::fopen(path, "wb");
    if (!f) return false;
    bool ok = std::fwrite(header, 1, sizeof(header), f) == sizeof(header);
    const std::size_t columns = j_end - j_begin;
    for (int li = i_begin; ok && li < i_end; ++li)
        ok = std::fwrite(&w[g.idx(li, j_begin)], sizeof(double), columns, f) == columns;
    const bool closed = std::fclose(f) == 0;
    return ok && closed;
#endif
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
    const double start = wall_seconds();
    int rank = 0, size = 1;
#ifdef USE_MPI
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (provided < MPI_THREAD_FUNNELED && rank == 0)
        std::fprintf(stderr, "warning: MPI thread support %d < MPI_THREAD_FUNNELED\n", provided);
#endif
    int iteration_limit = 0;
    int first = 1;
    bool overlap = true;
    while (first < argc && std::strncmp(argv[first], "--", 2) == 0) {
        if (overlap && std::strcmp(argv[first], "--no-overlap") == 0) {
            overlap = false;
            ++first;
        } else if (!iteration_limit && std::strcmp(argv[first], "--max-iters") == 0 &&
                   first + 1 < argc && read_iteration_limit(argv[first + 1], iteration_limit)) {
            first += 2;
        } else {
            break;
        }
    }
    if (argc - first < 2 || argc - first > 4 || std::strncmp(argv[first], "--", 2) == 0) {
        if (rank == 0) std::fprintf(stderr, "usage: %s [--no-overlap] [--max-iters K] M N [delta] [solution.bin]\n", argv[0]);
        finish();
        return 1;
    }
    Problem pb;
    pb.overlap = overlap;
    Grid &g = pb.g;
    bool valid_grid = true;
    if (iteration_limit) {
        valid_grid = read_iteration_limit(argv[first], g.M) && read_iteration_limit(argv[first + 1], g.N);
    } else {
        g.M = std::atoi(argv[first]);
        g.N = std::atoi(argv[first + 1]);
    }
    const double delta = argc > first + 2 ? std::atof(argv[first + 2]) : 1e-6;
    const char *out = argc > first + 3 ? argv[first + 3] : nullptr;
    if (iteration_limit && (!valid_grid || g.M < 2 || g.N < 2 || (1LL + g.M) * (1LL + g.N) > INT_MAX ||
                            !std::isfinite(delta) || delta <= 0.0)) {
        if (rank == 0) std::fprintf(stderr, "invalid grid or delta for a fixed-iteration run\n");
        finish();
        return 1;
    }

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
    const double solve_start = wall_seconds();
    CpuTimings timings;
    CpuTimings *profile = iteration_limit ? &timings : nullptr;
    setup_problem(pb, profile);
    const double alloc_start = profile ? wall_seconds() : 0.0;
    Field w(g.size(), 0.0);
    if (profile) timings.seconds[allocation] += wall_seconds() - alloc_start;
    const CGResult res = solve_cg(pb, delta, w, iteration_limit, profile);
    const double solve_end = wall_seconds();
    double t = solve_end - solve_start;
#ifdef USE_MPI
    if (!profile) {
        double tmax = 0.0;
        MPI_Reduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, g.comm);
        if (rank == 0) t = tmax;
    }
#endif

    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    if (!profile && rank == 0) {
        print_result(g, size, Px, Py, threads, delta, res, t);
        std::puts("");
    }
    int rc = profile && !res.converged && !res.iteration_limit_reached ? 2 : 0;
    if (out && !write_solution(out, g, rank, w)) {
        if (rank == 0) std::fprintf(stderr, "cannot write %s\n", out);
        rc = 1;
    }
    if (!profile) {
        finish();
        return rc;
    }

    const double output_end = wall_seconds();
    double elapsed[] = {solve_start - start, t, output_end - solve_end};
#ifdef USE_MPI
    CpuTimings max_timings;
    double max_elapsed[3];
    MPI_Reduce(timings.seconds, max_timings.seconds, cpu_phase_count, MPI_DOUBLE, MPI_MAX, 0, g.comm);
    MPI_Reduce(elapsed, max_elapsed, 3, MPI_DOUBLE, MPI_MAX, 0, g.comm);
    if (rank == 0) {
        timings = max_timings;
        std::memcpy(elapsed, max_elapsed, sizeof(elapsed));
    }
    MPI_Comm_free(&g.comm);
#endif
    Field().swap(w);
    Field().swap(pb.Q);
    Field().swap(pb.B);
    Field().swap(pb.Dinv);
    finish();
    const double end = wall_seconds();
    if (rank == 0) {
        print_result(g, size, Px, Py, threads, delta, res, elapsed[1]);
        std::printf(" max_iters=%d limit_reached=%d init=%.6f solve=%.6f output=%.6f finish=%.6f total=%.6f",
                    iteration_limit, int(res.iteration_limit_reached), elapsed[0], elapsed[1], elapsed[2],
                    end - output_end, end - start);
        std::printf(" overlap=%d", int(overlap));
        const char *names[cpu_phase_count] = {
            "allocation", "coefficients", "dot", "functional", "apply", "residual",
            "preconditioner", "axpy", "direction", "halo_total", "halo_mpi", "allreduce", "halo_wait"
        };
        for (int i = 0; i < cpu_phase_count; ++i)
            std::printf(" %s=%.6f", names[i], timings.seconds[i]);
        std::puts("");
    }
    return rc;
}
