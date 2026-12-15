#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "decomp.h"
#include "geometry.h"
#include "solver.h"

namespace {

double now()
{
    using Clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

bool read_size(const char *arg, int &size, int minimum = 2)
{
    char *end;
    errno = 0;
    const long value = std::strtol(arg, &end, 10);
    if (errno || end == arg || *end != '\0' || value < minimum || value > INT_MAX - 2) return false;
    size = int(value);
    return true;
}

bool read_delta(const char *arg, double &delta)
{
    char *end;
    errno = 0;
    delta = std::strtod(arg, &end);
    return !errno && end != arg && *end == '\0' && std::isfinite(delta) && delta > 0.0;
}

void set_boundary(const Grid &g, int i_begin, int i_end, int j_begin, int j_end, Field &w)
{
    for (int i = i_begin; i < i_end; ++i) {
        const double x = g.A1 + (g.i0 + i - 1) * g.h1;
        if (j_begin == 0) w[g.idx(i, 0)] = geometry::phi(x, g.A2);
        if (j_end == g.ny + 2) w[g.idx(i, g.ny + 1)] = geometry::phi(x, g.B2);
    }
    for (int j = 1; j <= g.ny; ++j) {
        const double y = g.A2 + (g.j0 + j - 1) * g.h2;
        if (i_begin == 0) w[g.idx(0, j)] = geometry::phi(g.A1, y);
        if (i_end == g.nx + 2) w[g.idx(g.nx + 1, j)] = geometry::phi(g.B1, y);
    }
}

bool all_ok(MPI_Comm comm, bool local_ok)
{
    const int local = local_ok;
    int total;
    MPI_Allreduce(&local, &total, 1, MPI_INT, MPI_MIN, comm);
    return total != 0;
}

bool write_solution(const char *path, const Grid &g, int rank, Field &w)
{
    const int i_begin = g.nb_xm == MPI_PROC_NULL ? 0 : 1;
    const int j_begin = g.nb_ym == MPI_PROC_NULL ? 0 : 1;
    const int i_end = g.nx + 1 + (g.nb_xp == MPI_PROC_NULL);
    const int j_end = g.ny + 1 + (g.nb_yp == MPI_PROC_NULL);
    set_boundary(g, i_begin, i_end, j_begin, j_end, w);

    MPI_File file;
    const int mode = MPI_MODE_CREATE | MPI_MODE_WRONLY;
    if (MPI_File_open(g.comm, path, mode, MPI_INFO_NULL, &file) != MPI_SUCCESS) return false;

    const int mn[2] = {g.M, g.N};
    const double box[4] = {g.A1, g.B1, g.A2, g.B2};
    constexpr int header_size = sizeof(mn) + sizeof(box);
    const int shape[2] = {g.M + 1, g.N + 1};
    const int block[2] = {i_end - i_begin, j_end - j_begin};
    const int start[2] = {g.i0 + i_begin - 1, g.j0 + j_begin - 1};
    const MPI_Offset file_size = header_size + MPI_Offset(shape[0]) * shape[1] * sizeof(double);
    bool ok = all_ok(g.comm, MPI_File_set_size(file, file_size) == MPI_SUCCESS);
    if (ok) {
        bool header_ok = true;
        if (rank == 0) {
            unsigned char header[header_size];
            std::memcpy(header, mn, sizeof(mn));
            std::memcpy(header + sizeof(mn), box, sizeof(box));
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
            ok = MPI_File_write_all(file, w.data() + g.idx(i_begin, j_begin), 1, local_block,
                                    &status) == MPI_SUCCESS &&
                 MPI_Get_elements_x(&status, MPI_DOUBLE, &written) == MPI_SUCCESS &&
                 written == MPI_Count(block[0]) * block[1];
        }
        MPI_Type_free(&local_block);
        MPI_Type_free(&file_block);
    }
    const bool closed = MPI_File_close(&file) == MPI_SUCCESS;
    return all_ok(g.comm, ok && closed);
}

void print_timings(const Timings &timings)
{
    const char *names[phase_count] = {
        "allocation", "coefficients", "restart", "apply", "step", "direction",
        "rollback", "reduction", "pack_halo", "unpack_halo", "h2d", "d2h", "halo_mpi", "allreduce",
        "halo_wait"
    };
    for (int i = 0; i < phase_count; ++i)
        std::printf(" %s=%.6f", names[i], timings.seconds[i]);
}

}

int main(int argc, char **argv)
{
    const double start = now();
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    Grid g = {};
    double delta = 1e-6;
    int iteration_limit = 0;
    int first = 1;
    bool overlap = true;
    while (first < argc && std::strncmp(argv[first], "--", 2) == 0) {
        if (overlap && std::strcmp(argv[first], "--no-overlap") == 0) {
            overlap = false;
            ++first;
        } else if (!iteration_limit && std::strcmp(argv[first], "--max-iters") == 0 &&
                   first + 1 < argc && read_size(argv[first + 1], iteration_limit, 1)) {
            first += 2;
        } else {
            break;
        }
    }
    const int positional = argc - first;
    if (positional < 2 || positional > 4 ||
        !read_size(argv[first], g.M) || !read_size(argv[first + 1], g.N) ||
        1LL * (g.M - 1) * (g.N - 1) > INT_MAX || (positional > 2 && !read_delta(argv[first + 2], delta))) {
        if (rank == 0)
            std::fprintf(stderr, "usage: %s [--no-overlap] [--max-iters K] M N [delta] [solution.bin]\n"
                                 "M,N >= 2, (M-1)*(N-1) <= INT_MAX, delta > 0\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    const char *out = positional == 4 ? argv[first + 3] : nullptr;
    g.A1 = 0.9; g.B1 = 3.1; g.A2 = -1.65; g.B2 = 1.65;
    g.h1 = (g.B1 - g.A1) / g.M;
    g.h2 = (g.B2 - g.A2) / g.N;

    int Px, Py;
    if (!choose_split(size, g.M - 1, g.N - 1, Px, Py)) {
        if (rank == 0)
            std::fprintf(stderr, "no valid %d-domain split for %dx%d\n", size, g.M, g.N);
        MPI_Finalize();
        return 1;
    }

    int dims[2] = {Px, Py}, periods[2] = {0, 0}, coords[2];
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &g.comm);
    MPI_Cart_coords(g.comm, rank, 2, coords);
    MPI_Cart_shift(g.comm, 0, 1, &g.nb_xm, &g.nb_xp);
    MPI_Cart_shift(g.comm, 1, 1, &g.nb_ym, &g.nb_yp);
    block_range(g.M - 1, Px, coords[0], g.i0, g.nx);
    block_range(g.N - 1, Py, coords[1], g.j0, g.ny);
    ++g.i0;
    ++g.j0;

    select_cuda_device(g.comm);
    MPI_Barrier(g.comm);
    const double solve_start = now();
    Timings timings;
    Field w;
    const CGResult res = solve_cg(g, delta, iteration_limit, out ? &w : nullptr, timings, overlap);
    const double solve_end = now();

    int rc = (res.converged || res.iteration_limit_reached) ? 0 : 2;
    if (out && !write_solution(out, g, rank, w)) {
        if (rank == 0) std::fprintf(stderr, "cannot write %s\n", out);
        rc = 1;
    }
    const double output_end = now();

    Timings max_timings;
    double elapsed[] = {solve_start - start, solve_end - solve_start, output_end - solve_end};
    double max_elapsed[3];
    MPI_Reduce(timings.seconds, max_timings.seconds, phase_count, MPI_DOUBLE, MPI_MAX, 0, g.comm);
    MPI_Reduce(elapsed, max_elapsed, 3, MPI_DOUBLE, MPI_MAX, 0, g.comm);
    MPI_Comm_free(&g.comm);
    MPI_Finalize();
    const double end = now();

    if (rank == 0) {
        std::printf("build=mpi_cuda M=%d N=%d procs=%d split=%dx%d delta=%g iters=%lld restarts=%d "
                    "converged=%d diff=%.3e J=%.10e time=%.6f init=%.6f solve=%.6f output=%.6f finish=%.6f",
                    g.M, g.N, size, Px, Py, delta, res.iters, res.restarts, int(res.converged),
                    res.diff, res.J, end - start, max_elapsed[0], max_elapsed[1],
                    max_elapsed[2], end - output_end);
        if (iteration_limit)
            std::printf(" max_iters=%d limit_reached=%d", iteration_limit, int(res.iteration_limit_reached));
        std::printf(" overlap=%d", int(overlap));
        print_timings(max_timings);
        std::puts("");
    }
    return rc;
}
