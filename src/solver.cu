#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "geometry.h"
#include "solver.h"

namespace {

constexpr int warp_size = 32;
constexpr int threads = 256;
constexpr int warps = threads / warp_size;
constexpr double j_noise = 1e-13;

void check(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess) return;
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    std::fprintf(stderr, "rank %d: %s: %s\n", rank, operation, cudaGetErrorString(status));
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count)
    {
        if (count) check(cudaMalloc(reinterpret_cast<void **>(&data), count * sizeof(T)), "cudaMalloc");
    }

    ~DeviceBuffer() { if (data) cudaFree(data); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    T *data = nullptr;
};

template <typename T>
class HostBuffer {
public:
    explicit HostBuffer(std::size_t count)
    {
        if (count) check(cudaMallocHost(reinterpret_cast<void **>(&data), count * sizeof(T)), "cudaMallocHost");
    }

    ~HostBuffer() { if (data) cudaFreeHost(data); }
    HostBuffer(const HostBuffer &) = delete;
    HostBuffer &operator=(const HostBuffer &) = delete;

    T *data = nullptr;
};

class GpuTimer {
public:
    explicit GpuTimer(Timings &timings) : timings(timings)
    {
        for (auto &sample : samples) {
            check(cudaEventCreate(&sample.start), "cudaEventCreate");
            check(cudaEventCreate(&sample.end), "cudaEventCreate");
        }
    }

    ~GpuTimer()
    {
        for (auto &sample : samples) {
            cudaEventDestroy(sample.start);
            cudaEventDestroy(sample.end);
        }
    }

    template <typename Operation>
    void record(Phase phase, Operation operation)
    {
        if (used == capacity) collect();
        Sample &sample = samples[used++];
        sample.phase = phase;
        check(cudaEventRecord(sample.start, 0), "cudaEventRecord");
        operation();
        check(cudaGetLastError(), "CUDA operation");
        check(cudaEventRecord(sample.end, 0), "cudaEventRecord");
    }

    void collect()
    {
        if (used == 0) return;
        check(cudaEventSynchronize(samples[used - 1].end), "cudaEventSynchronize");
        for (int i = 0; i < used; ++i) {
            float ms;
            check(cudaEventElapsedTime(&ms, samples[i].start, samples[i].end), "cudaEventElapsedTime");
            timings.seconds[samples[i].phase] += ms * 1e-3;
        }
        used = 0;
    }

private:
    struct Sample {
        cudaEvent_t start, end;
        Phase phase;
    };

    static constexpr int capacity = 16;
    Sample samples[capacity];
    int used = 0;
    Timings &timings;
};

struct Layout {
    unsigned int count, ny;

    __device__ std::size_t index(unsigned int point) const
    {
        return std::size_t(point) + 2 * std::size_t(point / ny) + ny + 3;
    }
};

struct StencilDomain {
    Layout layout;
    unsigned int x_begin, x_end, y_begin, y_end;

    unsigned int interior_count() const { return (x_end - x_begin) * (y_end - y_begin); }

    template <bool boundary>
    __device__ std::size_t index(unsigned int i) const
    {
        const unsigned int width = y_end - y_begin;
        const unsigned int ny = layout.ny;
        const std::size_t stride = std::size_t(ny) + 2;
        if (!boundary)
            return (x_begin + i / width + 1) * stride + y_begin + i % width + 1;

        // Full x faces, then the y faces between them, without repeating corners.
        const unsigned int front = x_begin * ny;
        if (i < front) return layout.index(i);
        i -= front;
        const unsigned int side_width = ny - width;
        const unsigned int sides = (x_end - x_begin) * side_width;
        if (i >= sides) return layout.index(x_end * ny + (i - sides));
        const unsigned int j = i % side_width;
        return (x_begin + i / side_width + 1) * stride + j + (j < y_begin ? 0 : width) + 1;
    }
};

struct Vectors {
    double *q, *b, *dinv, *w, *r, *p, *ap;
};

struct Sums {
    double first, second;
};

__device__ unsigned int thread_index()
{
    return blockIdx.x * blockDim.x + threadIdx.x;
}

__device__ unsigned int thread_stride()
{
    return gridDim.x * blockDim.x;
}

__device__ void write_warp_sums(Sums value, Sums *out)
{
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        value.first += __shfl_down_sync(0xffffffffu, value.first, offset);
        value.second += __shfl_down_sync(0xffffffffu, value.second, offset);
    }
    if (threadIdx.x % warp_size == 0)
        out[blockIdx.x * warps + threadIdx.x / warp_size] = value;
}

__device__ double apply_A_at(Layout layout, const Vectors &v, const double *u,
                             std::size_t k, double c1, double c2)
{
    const std::size_t stride = std::size_t(layout.ny) + 2;
    const double center = u[k];
    return c1 * (2.0 * center - u[k - stride] - u[k + stride]) +
           c2 * (2.0 * center - u[k - 1] - u[k + 1]) + v.q[k] * center;
}

__global__ void setup_problem_kernel(Grid g, Layout layout, Vectors v, double c1, double c2,
                                     double cell, double eps2)
{
    for (unsigned int point = thread_index(); point < layout.count; point += thread_stride()) {
        const int gi = g.i0 + int(point / layout.ny);
        const int gj = g.j0 + int(point % layout.ny);
        const std::size_t k = layout.index(point);
        const double x = g.A1 + gi * g.h1, y = g.A2 + gj * g.h2;
        const double a = geometry::cell_area(x - 0.5 * g.h1, x + 0.5 * g.h1,
                                             y - 0.5 * g.h2, y + 0.5 * g.h2);
        const double frac = ::fmin(1.0, a / cell);
        const double q = (1.0 - frac) / eps2;
        double b = frac + q * geometry::phi(x, y);
        if (gi == 1) b += c1 * geometry::phi(g.A1, y);
        if (gi == g.M - 1) b += c1 * geometry::phi(g.B1, y);
        if (gj == 1) b += c2 * geometry::phi(x, g.A2);
        if (gj == g.N - 1) b += c2 * geometry::phi(x, g.B2);
        v.q[k] = q;
        v.b[k] = b;
        v.dinv[k] = 1.0 / (2.0 * c1 + 2.0 * c2 + q);
    }
}

enum class OperatorStep { apply_to_direction, restart_from_residual };

template <OperatorStep operation, bool needs_halo>
__global__ void apply_A_kernel(StencilDomain domain, unsigned int count, Vectors v,
                              double c1, double c2, double cell, Sums *parts)
{
    constexpr bool recompute_residual = operation == OperatorStep::restart_from_residual;
    Sums sums = {};
    const double *u = recompute_residual ? v.w : v.p;
    for (unsigned int i = thread_index(); i < count; i += thread_stride()) {
        const std::size_t k = domain.index<needs_halo>(i);
        const double au = apply_A_at(domain.layout, v, u, k, c1, c2);
        if (recompute_residual) {
            const double r = v.b[k] - au;
            const double z = v.dinv[k] * r;
            v.r[k] = r;
            v.p[k] = z;
            sums.first += (cell * z) * r;
            sums.second += (cell * u[k]) * (v.b[k] + r);
        } else {
            const double p = u[k];
            const double weighted_p = cell * p;
            v.ap[k] = au;
            sums.first += weighted_p * au;
            sums.second += weighted_p * p;
        }
    }
    write_warp_sums(sums, parts);
}

__global__ void update_solution_and_residual_kernel(Layout layout, Vectors v, double alpha,
                                                   double cell, Sums *parts)
{
    Sums sums = {};
    for (unsigned int point = thread_index(); point < layout.count; point += thread_stride()) {
        const std::size_t k = layout.index(point);
        const double w = v.w[k] + alpha * v.p[k];
        const double r = v.r[k] - alpha * v.ap[k];
        const double z = v.dinv[k] * r;
        v.w[k] = w;
        v.r[k] = r;
        sums.first += (cell * z) * r;
        sums.second += (cell * w) * (v.b[k] + r);
    }
    write_warp_sums(sums, parts);
}

__global__ void update_direction_kernel(Layout layout, Vectors v, double beta)
{
    for (unsigned int point = thread_index(); point < layout.count; point += thread_stride()) {
        const std::size_t k = layout.index(point);
        v.p[k] = v.dinv[k] * v.r[k] + beta * v.p[k];
    }
}

__global__ void rollback_solution_kernel(Layout layout, Vectors v, double alpha)
{
    for (unsigned int point = thread_index(); point < layout.count; point += thread_stride()) {
        const std::size_t k = layout.index(point);
        v.w[k] -= alpha * v.p[k];
    }
}

__global__ void sum_partials_kernel(const Sums *parts, int count, Sums *out)
{
    Sums sums = {};
    for (int k = threadIdx.x; k < count; k += blockDim.x) {
        sums.first += parts[k].first;
        sums.second += parts[k].second;
    }
    write_warp_sums(sums, out);
}

Sums global_sum(MPI_Comm comm, int count, const Sums *parts, Sums *device, Sums *host,
                GpuTimer &timer, Timings &timings)
{
    timer.record(reduction, [&] { sum_partials_kernel<<<1, threads>>>(parts, count, device); });
    timer.record(download, [&] {
        check(cudaMemcpyAsync(host, device, warps * sizeof(Sums), cudaMemcpyDeviceToHost), "download sums");
    });
    timer.collect();

    double local[2] = {};
    for (int i = 0; i < warps; ++i) {
        local[0] += host[i].first;
        local[1] += host[i].second;
    }
    double total[2];
    const double start = MPI_Wtime();
    MPI_Allreduce(local, total, 2, MPI_DOUBLE, MPI_SUM, comm);
    timings.seconds[allreduce] += MPI_Wtime() - start;
    return {total[0], total[1]};
}

struct Faces {
    int nx, ny;
    unsigned int mask;

    std::size_t count() const { return 2 * (std::size_t(nx) + ny); }
};

__global__ void halo_kernel(Faces faces, std::size_t count, double *field, double *packed, bool unpack)
{
    const std::size_t stride = std::size_t(faces.ny) + 2;
    const std::size_t rows = 2 * std::size_t(faces.ny);
    for (std::size_t i = thread_index(); i < count; i += thread_stride()) {
        unsigned int face;
        std::size_t slot;
        if (i < rows) {
            face = i / faces.ny;
            const unsigned int row = face == 0 ? (unpack ? 0 : 1) :
                                                (unpack ? faces.nx + 1 : faces.nx);
            slot = row * stride + 1 + i % faces.ny;
        } else {
            const std::size_t j = i - rows;
            face = 2 + j % 2;
            const unsigned int col = face == 2 ? (unpack ? 0 : 1) :
                                                (unpack ? faces.ny + 1 : faces.ny);
            slot = (1 + j / 2) * stride + col;
        }
        if ((faces.mask & (1u << face)) == 0) continue;
        if (unpack) field[slot] = packed[i];
        else packed[i] = field[slot];
    }
}

unsigned int kernel_blocks(std::size_t count)
{
    return std::min((count + threads - 1) / threads, std::size_t(1024));
}

class Halo {
public:
    Halo(const Grid &g, bool overlap)
        : g(g), overlap(overlap), peers{g.nb_xm, g.nb_xp, g.nb_ym, g.nb_yp},
          faces{g.nx, g.ny, active_mask(peers)}, count(faces.mask ? faces.count() : 0),
          offsets{0, std::size_t(g.ny), 2 * std::size_t(g.ny), 2 * std::size_t(g.ny) + 1},
          gpu(count), host(2 * count)
    {
        if (count) {
            MPI_Type_vector(g.nx, 1, 2, MPI_DOUBLE, &column);
            MPI_Type_commit(&column);
            std::fill_n(host.data + count, count, 0.0);
            check(cudaMemset(gpu.data, 0, count * sizeof(double)), "initialize halo buffer");
        }
    }

    ~Halo()
    {
        if (column != MPI_DATATYPE_NULL) MPI_Type_free(&column);
    }

    void start_exchange(double *field, GpuTimer &timer, Timings &timings)
    {
        if (count == 0) return;
        const double receive_start = MPI_Wtime();
        pending = 0;
        double *send = host.data, *recv = host.data + count;
        for (int i = 0; i < 4; ++i) {
            if (peers[i] == MPI_PROC_NULL) continue;
            MPI_Irecv(recv + offsets[i], i < 2 ? g.ny : 1, i < 2 ? MPI_DOUBLE : column,
                      peers[i], i ^ 1, g.comm, &requests[pending++]);
        }
        timings.seconds[halo_mpi] += MPI_Wtime() - receive_start;

        const unsigned int blocks = kernel_blocks(count);
        const std::size_t bytes = count * sizeof(double);
        timer.record(pack_halo, [&] { halo_kernel<<<blocks, threads>>>(faces, count, field, gpu.data, false); });
        timer.record(download, [&] {
            check(cudaMemcpyAsync(send, gpu.data, bytes, cudaMemcpyDeviceToHost), "download halos");
        });
        timer.collect();

        const double send_start = MPI_Wtime();
        for (int i = 0; i < 4; ++i) {
            if (peers[i] == MPI_PROC_NULL) continue;
            MPI_Isend(send + offsets[i], i < 2 ? g.ny : 1, i < 2 ? MPI_DOUBLE : column,
                      peers[i], i, g.comm, &requests[pending++]);
        }
        timings.seconds[halo_mpi] += MPI_Wtime() - send_start;
        if (!overlap) wait(timings);
    }

    void finish_exchange(double *field, GpuTimer &timer, Timings &timings)
    {
        if (count == 0) return;
        if (overlap) wait(timings);

        const unsigned int blocks = kernel_blocks(count);
        const std::size_t bytes = count * sizeof(double);
        timer.record(upload, [&] {
            check(cudaMemcpyAsync(gpu.data, host.data + count, bytes, cudaMemcpyHostToDevice), "upload halos");
        });
        timer.record(unpack_halo, [&] { halo_kernel<<<blocks, threads>>>(faces, count, field, gpu.data, true); });
    }

private:
    void wait(Timings &timings)
    {
        const double start = MPI_Wtime();
        MPI_Waitall(pending, requests, MPI_STATUSES_IGNORE);
        const double elapsed = MPI_Wtime() - start;
        timings.seconds[halo_wait] += elapsed;
        timings.seconds[halo_mpi] += elapsed;
    }

    static unsigned int active_mask(const int (&neighbors)[4])
    {
        unsigned int mask = 0;
        for (int i = 0; i < 4; ++i)
            if (neighbors[i] != MPI_PROC_NULL) mask |= 1u << i;
        return mask;
    }

    const Grid &g;
    const bool overlap;
    int peers[4];
    Faces faces;
    std::size_t count;
    std::size_t offsets[4];
    MPI_Datatype column = MPI_DATATYPE_NULL;
    MPI_Request requests[8];
    int pending = 0;
    DeviceBuffer<double> gpu;
    HostBuffer<double> host;
};

template <OperatorStep operation>
int apply_A_and_accumulate(const StencilDomain &domain, Vectors v, double c1, double c2, double cell,
                           Sums *parts, Halo *halo, GpuTimer &timer, Timings &timings)
{
    constexpr bool recompute_residual = operation == OperatorStep::restart_from_residual;
    const unsigned int inside = domain.interior_count();
    const unsigned int outside = domain.layout.count - inside;
    const unsigned int inner_blocks = kernel_blocks(inside), outer_blocks = kernel_blocks(outside);
    const Phase phase = recompute_residual ? restart : apply;
    double *field = recompute_residual ? v.w : v.p;
    if (halo) halo->start_exchange(field, timer, timings);
    if (inside) timer.record(phase, [&] {
        apply_A_kernel<operation, false><<<inner_blocks, threads>>>(domain, inside, v, c1, c2, cell, parts);
    });
    if (halo) halo->finish_exchange(field, timer, timings);
    if (outside) timer.record(phase, [&] {
        apply_A_kernel<operation, true><<<outer_blocks, threads>>>(domain, outside, v, c1, c2, cell,
                                                                 parts + inner_blocks * warps);
    });
    return (inner_blocks + outer_blocks) * warps;
}

}

void select_cuda_device(MPI_Comm comm)
{
    MPI_Comm node;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    int local_rank;
    MPI_Comm_rank(node, &local_rank);
    MPI_Comm_free(&node);

    int devices;
    check(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    if (devices == 0) check(cudaErrorNoDevice, "cudaGetDeviceCount");
    check(cudaSetDevice(local_rank % devices), "cudaSetDevice");
    check(cudaFree(nullptr), "initialize CUDA");
}

CGResult solve_cg(const Grid &g, double delta, int iteration_limit, Field *solution, Timings &timings,
                  bool overlap)
{
    const double allocate_start = MPI_Wtime();
    const unsigned int nx = g.nx, ny = g.ny;
    const Layout layout = {nx * ny, ny};
    const StencilDomain full = {layout, 0, nx, 0, ny};
    const unsigned int x_begin = g.nb_xm != MPI_PROC_NULL, y_begin = g.nb_ym != MPI_PROC_NULL;
    const StencilDomain split = {layout,
        x_begin, std::max(x_begin, nx - (g.nb_xp != MPI_PROC_NULL)),
        y_begin, std::max(y_begin, ny - (g.nb_yp != MPI_PROC_NULL))};
    const unsigned int blocks = kernel_blocks(layout.count);
    const unsigned int inside = split.interior_count();
    const unsigned int split_blocks = kernel_blocks(inside) + kernel_blocks(layout.count - inside);
    const int part_count = std::max(blocks, split_blocks) * warps;
    const std::size_t n = g.size();
    DeviceBuffer<double> storage(7 * n);
    Vectors v = {storage.data, storage.data + n, storage.data + 2 * n, storage.data + 3 * n,
                 storage.data + 4 * n, storage.data + 5 * n, storage.data + 6 * n};
    DeviceBuffer<Sums> parts(part_count), combined(warps);
    HostBuffer<Sums> sums(warps);
    Halo halo(g, overlap);
    GpuTimer timer(timings);
    timings.seconds[allocation] += MPI_Wtime() - allocate_start;
    timer.record(allocation, [&] {
        check(cudaMemsetAsync(v.w, 0, n * sizeof(double)), "initialize w");
        check(cudaMemsetAsync(v.p, 0, n * sizeof(double)), "initialize p");
    });

    const double c1 = 1.0 / (g.h1 * g.h1), c2 = 1.0 / (g.h2 * g.h2);
    const double cell = g.h1 * g.h2;
    const double h = std::max(g.h1, g.h2);
    timer.record(coefficients, [&] {
        setup_problem_kernel<<<blocks, threads>>>(g, layout, v, c1, c2, cell, h * h * h * h);
    });

    const auto sum_products = [&](int count) {
        return global_sum(g.comm, count, parts.data, combined.data, sums.data, timer, timings);
    };
    const auto restart_from_residual = [&](const StencilDomain &domain, Halo *neighbors) {
        const int count = apply_A_and_accumulate<OperatorStep::restart_from_residual>(
            domain, v, c1, c2, cell, parts.data, neighbors, timer, timings);
        return sum_products(count);
    };

    const long long natural_limit = 1LL * (g.M - 1) * (g.N - 1) + 1;
    const long long max_iters = iteration_limit ? std::min(natural_limit, 1LL * iteration_limit) : natural_limit;
    using Clock = std::chrono::steady_clock;
    int rank = 0;
    Clock::time_point iteration_start;
    if (iteration_limit) {
        MPI_Comm_rank(g.comm, &rank);
        timer.collect();
        iteration_start = Clock::now();
    }
    CGResult res = {};
    Sums current = restart_from_residual(full, nullptr);
    double J = -0.5 * current.second;
    bool just_restarted = false;
    while (res.iters < max_iters && std::isfinite(current.first) && std::isfinite(J)) {
        if (current.first == 0.0) {
            res.diff = 0.0;
            res.converged = true;
            break;
        }
        const int count = apply_A_and_accumulate<OperatorStep::apply_to_direction>(
            split, v, c1, c2, cell, parts.data, &halo, timer, timings);
        const Sums products = sum_products(count);
        if (products.first <= 0.0 || !std::isfinite(products.first) || !std::isfinite(products.second)) break;
        const double alpha = current.first / products.first;
        if (!std::isfinite(alpha)) break;
        timer.record(step, [&] {
            update_solution_and_residual_kernel<<<blocks, threads>>>(layout, v, alpha, cell, parts.data);
        });
        ++res.iters;
        const Sums next = sum_products(blocks * warps);
        const double J_new = -0.5 * next.second;
        if (!std::isfinite(J_new) || !std::isfinite(next.first) ||
            J_new > J + j_noise * std::fabs(J)) {
            timer.record(rollback, [&] { rollback_solution_kernel<<<blocks, threads>>>(layout, v, alpha); });
            ++res.restarts;
            if (just_restarted) break;
            just_restarted = true;
            current = restart_from_residual(split, &halo);
            continue;
        }
        just_restarted = false;
        J = J_new;
        res.diff = std::fabs(alpha) * std::sqrt(products.second);
        if (iteration_limit && rank == 0 && res.iters % 250 == 0 && std::isfinite(res.diff)) {
            const double seconds = std::chrono::duration<double>(Clock::now() - iteration_start).count();
            std::printf("progress iters=%lld iteration_seconds=%.2f\n", res.iters, seconds);
            std::fflush(stdout);
        }
        if (res.diff < delta) {
            res.converged = true;
            break;
        }
        if (res.iters == iteration_limit && std::isfinite(res.diff)) {
            res.iteration_limit_reached = true;
            break;
        }

        const double beta = next.first / current.first;
        if (!std::isfinite(beta)) break;
        timer.record(direction, [&] { update_direction_kernel<<<blocks, threads>>>(layout, v, beta); });
        current = next;
    }
    res.J = J;
    timer.collect();
    if (iteration_limit) {
        int device;
        char pci[32];
        std::size_t free_bytes, total_bytes;
        check(cudaGetDevice(&device), "get CUDA device");
        check(cudaDeviceGetPCIBusId(pci, sizeof(pci), device), "get GPU PCI address");
        check(cudaMemGetInfo(&free_bytes, &total_bytes), "measure GPU memory");
        std::printf("gpu_memory rank=%d pci=%s used_bytes=%zu total_bytes=%zu\n",
                    rank, pci, total_bytes - free_bytes, total_bytes);
    }
    if (solution) {
        solution->resize(n);
        const double start = MPI_Wtime();
        check(cudaMemcpy(solution->data(), v.w, n * sizeof(double), cudaMemcpyDeviceToHost), "download solution");
        timings.seconds[download] += MPI_Wtime() - start;
    }
    return res;
}
