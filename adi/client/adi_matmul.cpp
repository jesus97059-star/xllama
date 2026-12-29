// ADI phase 1: one matrix multiplication on a remote GPU, checked and timed.
//
// The quantized weight matrix is sent once and stays on the worker. Each trial sends
// an F32 activation block, runs MUL_MAT remotely and reads the result back. A control
// trial moves the same bytes without computing, so network and compute separate.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-rpc.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace {

constexpr double kMaxNmse = 5e-4; // the bound llama.cpp's own backend test uses for MUL_MAT

[[noreturn]] void fail(const std::string& why) {
    std::fprintf(stderr, "error: %s\n", why.c_str());
    std::exit(1);
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct Summary {
    double min = 0, p50 = 0, p95 = 0, max = 0;
};

Summary summarize(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const auto at = [&](double q) { return v[std::size_t(std::ceil(q * double(v.size()))) - 1]; };
    return {v.front(), at(0.50), at(0.95), v.back()};
}

std::vector<float> random_floats(std::size_t n, unsigned seed, float sigma) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, sigma);
    std::vector<float> v(n);
    for (float& x : v)
        x = dist(rng);
    return v;
}

double nmse(const std::vector<float>& ref, const std::vector<float>& got) {
    double err = 0, norm = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]))
            return INFINITY;
        const double d = double(got[i]) - double(ref[i]);
        err += d * d;
        norm += double(ref[i]) * double(ref[i]);
    }
    return norm > 0 ? err / norm : INFINITY;
}

// One resident weight matrix on one backend. `weights` and `work` may differ.
class Matmul {
  public:
    Matmul(ggml_backend_t backend, ggml_backend_buffer_type_t weights,
           ggml_backend_buffer_type_t work, ggml_type type, int dim,
           const std::vector<std::uint8_t>& w)
        : backend_(backend), work_(work), dim_(dim) {
        ctx_w_.reset(ggml_init({ggml_tensor_overhead() * 2, nullptr, true}));
        w_ = ggml_new_tensor_2d(ctx_w_.get(), type, dim, dim);
        ggml_set_name(w_, "w");
        buf_w_.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_w_.get(), weights));
        if (!buf_w_)
            fail("cannot allocate the weight matrix");
        ggml_backend_buffer_set_usage(buf_w_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_tensor_set(w_, w.data(), 0, w.size());
        // Reading a few bytes back is the only acknowledgement that the upload arrived.
        std::uint8_t probe[16];
        ggml_backend_tensor_get(w_, probe, 0, sizeof(probe));
        upload_ms_ = ms_since(t0);
        if (std::memcmp(probe, w.data(), sizeof(probe)) != 0)
            fail("the weight matrix did not arrive intact");
    }

    double upload_ms() const {
        return upload_ms_;
    }

    void set_columns(int cols) {
        buf_x_.reset();
        ctx_x_.reset(
            ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true}));
        x_ = ggml_new_tensor_2d(ctx_x_.get(), GGML_TYPE_F32, dim_, cols);
        ggml_set_name(x_, "x");
        y_ = ggml_mul_mat(ctx_x_.get(), w_, x_);
        ggml_set_name(y_, "y");
        graph_ = ggml_new_graph(ctx_x_.get());
        ggml_build_forward_expand(graph_, y_);
        buf_x_.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_x_.get(), work_));
        if (!buf_x_)
            fail("cannot allocate the activation buffer");
    }

    // Wipes the result where it lives, so a graph that silently does nothing cannot pass.
    void wipe_result() {
        ggml_backend_tensor_memset(y_, 0, 0, ggml_nbytes(y_));
    }

    // Returns the trial's wall time. Without `compute`, y's stale bytes are read back.
    double trial(const std::vector<float>& x, std::vector<float>& y, bool compute) {
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_tensor_set(x_, x.data(), 0, ggml_nbytes(x_));
        if (compute && ggml_backend_graph_compute(backend_, graph_) != GGML_STATUS_SUCCESS)
            fail("graph execution failed");
        ggml_backend_tensor_get(y_, y.data(), 0, ggml_nbytes(y_));
        return ms_since(t0);
    }

  private:
    ggml_backend_t backend_;
    ggml_backend_buffer_type_t work_;
    int dim_;
    double upload_ms_ = 0;
    ggml_context_ptr ctx_w_, ctx_x_;
    ggml_backend_buffer_ptr buf_w_, buf_x_;
    ggml_tensor *w_ = nullptr, *x_ = nullptr, *y_ = nullptr;
    ggml_cgraph* graph_ = nullptr;
};

// llama.cpp aborts the process when a worker cannot be reached or drops the connection.
// This check turns the two common cases into a message.
void check_worker(const std::string& endpoint) {
    const auto colon = endpoint.rfind(':');
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<std::uint16_t>(std::atoi(endpoint.c_str() + colon + 1)));
    if (inet_pton(AF_INET, endpoint.substr(0, colon).c_str(), &addr.sin_addr) != 1)
        fail("--worker needs an IPv4 address, got " + endpoint);
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0)
        fail("cannot create a socket");
    timeval limit{5, 0};
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &limit, sizeof(limit));
    if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0)
        fail("no worker answers at " + endpoint + " (is the app running in the foreground?)");
    // The worker speaks only after the client does: an early close is a refusal.
    pollfd p{fd, POLLIN, 0};
    if (poll(&p, 1, 700) > 0)
        fail("the worker at " + endpoint + " refused this PC (check the allowed address)");
    close(fd);
}

// Mirrors timer_memory in src/bridge/adi_worker.cpp.
struct WorkerTimes {
    double wall_ms = 0, quant_ms = 0, gpu_ms = 0;
};

WorkerTimes adi_unpack_times(const std::string& endpoint) {
    std::size_t wall = 0, packed = 0;
    ggml_backend_rpc_get_device_memory(endpoint.c_str(), 2, &wall, &packed);
    return {double(wall) / 1e6, double(packed >> 32) / 1e6, double(packed & 0xffffffffu) / 1e6};
}

struct Options {
    std::string endpoint, csv;
    int dim = 3584, reps = 1000, threads = 6;
};

Options parse(int argc, char** argv) {
    Options o;
    const auto usage = [&] {
        std::fprintf(stderr,
                     "usage: %s --worker IP[:PORT] [--dim N] [--reps N] [--threads N] [--csv FILE]\n"
                     "       %s --local [...]        only the processors of this machine\n",
                     argv[0], argv[0]);
        std::exit(2);
    };
    bool local = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--local") {
            local = true;
            continue;
        }
        if (i + 1 >= argc)
            usage();
        const char* v = argv[++i];
        if (a == "--worker")
            o.endpoint = v;
        else if (a == "--csv")
            o.csv = v;
        else if (a == "--dim")
            o.dim = std::atoi(v);
        else if (a == "--reps")
            o.reps = std::atoi(v);
        else if (a == "--threads")
            o.threads = std::atoi(v);
        else
            usage();
    }
    if (local == !o.endpoint.empty() || o.dim <= 0 || o.dim % 256 != 0 || o.dim > 16384 ||
        o.reps < 3 || o.threads < 1)
        usage();
    if (!o.endpoint.empty() && o.endpoint.find(':') == std::string::npos)
        o.endpoint += ":50052";
    return o;
}

} // namespace

int main(int argc, char** argv) {
    const Options opt = parse(argc, argv);
    const ggml_type type = GGML_TYPE_Q4_K;
    const std::vector<int> columns = {1, 32, 512};
    const std::size_t dim = std::size_t(opt.dim);

    if (!opt.endpoint.empty())
        check_worker(opt.endpoint);
    std::printf("ADI remote matmul: %s weights %d x %d, F32 activations\n", ggml_type_name(type),
                opt.dim, opt.dim);
    const auto dense = random_floats(dim * dim, 1, 0.02f);
    std::vector<std::uint8_t> w(ggml_row_size(type, opt.dim) * dim);
    ggml_quantize_chunk(type, dense.data(), w.data(), 0, opt.dim, opt.dim, nullptr);

    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_cpu_set_n_threads(cpu.get(), opt.threads);
    // The plain CPU buffer keeps ggml's reference kernels: no repacked weights.
    ggml_backend_buffer_type_t host = ggml_backend_cpu_buffer_type();

    struct Target {
        std::string name;
        ggml_backend_ptr backend;
        ggml_backend_buffer_type_t weights, work;
        bool remote;
    };
    std::vector<Target> targets;
    targets.push_back({"cpu", nullptr, host, host, false});
    for (std::size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto t = ggml_backend_dev_type(dev);
        if (t != GGML_BACKEND_DEVICE_TYPE_GPU && t != GGML_BACKEND_DEVICE_TYPE_IGPU)
            continue;
        ggml_backend_ptr b(ggml_backend_dev_init(dev, nullptr));
        if (b)
            targets.push_back({ggml_backend_dev_name(dev), std::move(b),
                               ggml_backend_dev_buffer_type(dev), ggml_backend_dev_buffer_type(dev),
                               false});
    }
    if (!opt.endpoint.empty()) {
        ggml_backend_reg_t reg = ggml_backend_rpc_add_server(opt.endpoint.c_str());
        if (!reg || ggml_backend_reg_dev_count(reg) != 3)
            fail("this worker has no timer: install the ADI Worker built from the same commit");
        std::size_t free = 0, total = 0;
        ggml_backend_rpc_get_device_memory(opt.endpoint.c_str(), 1, &free, &total);
        if (total == 0)
            fail("no worker answers at " + opt.endpoint);
        std::printf("worker %s: %.0f MiB free of %.0f MiB\n", opt.endpoint.c_str(),
                    double(free) / 1048576.0, double(total) / 1048576.0);
        targets.push_back({"remote", ggml_backend_ptr(ggml_backend_rpc_init(opt.endpoint.c_str(), 1)),
                           ggml_backend_rpc_buffer_type(opt.endpoint.c_str(), 0),
                           ggml_backend_rpc_buffer_type(opt.endpoint.c_str(), 1), true});
    }

    std::vector<std::vector<float>> xs, refs;
    {
        Matmul m(cpu.get(), host, host, type, opt.dim, w);
        for (const int n : columns) {
            xs.push_back(random_floats(dim * std::size_t(n), 100u + unsigned(n), 1.0f));
            refs.emplace_back(dim * std::size_t(n));
            m.set_columns(n);
            m.trial(xs.back(), refs.back(), true);
        }
    }

    std::ofstream csv;
    if (!opt.csv.empty()) {
        csv.open(opt.csv);
        if (!csv)
            fail("cannot write " + opt.csv);
        csv << "target,cols,trial,kind,ms\n"; // kind worker_*: measured on the worker
    }
    std::printf("\n%-10s %5s %6s %9s %9s %9s %9s %10s %9s  %s\n", "target", "cols", "trials",
                "p50 ms", "p95 ms", "copy p50", "copy p95", "compute ms", "nmse", "check");
    bool all_ok = true;
    struct WorkerRow {
        int cols;
        Summary wall, quant, gpu;
    };
    std::vector<WorkerRow> worker_rows;
    for (auto& t : targets) {
        ggml_backend_t backend = t.backend ? t.backend.get() : cpu.get();
        Matmul m(backend, t.weights, t.work, type, opt.dim, w);
        if (t.remote)
            std::printf("remote weight upload: %.1f MB in %.1f ms\n", double(w.size()) / 1e6,
                        m.upload_ms());
        for (std::size_t c = 0; c < columns.size(); ++c) {
            const int n = columns[c];
            const int reps = n == 1 ? opt.reps : std::max(3, n == 32 ? opt.reps / 10 : opt.reps / 33);
            m.set_columns(n);
            std::vector<float> y(refs[c].size()), first(refs[c].size());
            m.wipe_result();
            m.trial(xs[c], first, true); // warm-up, and the determinism reference
            const double error = nmse(refs[c], first);
            bool same = true;
            std::vector<double> run, copy, wall, quant, gpu;
            for (int r = 0; r < reps; ++r) {
                // Interleaved, so a network spike does not fall on one kind only.
                copy.push_back(m.trial(xs[c], y, false));
                std::fill(y.begin(), y.end(), NAN);
                m.wipe_result(); // not timed
                run.push_back(m.trial(xs[c], y, true));
                same = same && std::memcmp(y.data(), first.data(), y.size() * sizeof(float)) == 0;
                if (t.remote) {
                    const WorkerTimes w_ms = adi_unpack_times(opt.endpoint); // not timed
                    wall.push_back(w_ms.wall_ms);
                    quant.push_back(w_ms.quant_ms);
                    gpu.push_back(w_ms.gpu_ms);
                    if (csv.is_open())
                        csv << t.name << ',' << n << ',' << r << ",worker_wall," << wall.back() << '\n'
                            << t.name << ',' << n << ',' << r << ",worker_quant," << quant.back() << '\n'
                            << t.name << ',' << n << ',' << r << ",worker_gpu," << gpu.back() << '\n';
                }
                if (csv.is_open())
                    csv << t.name << ',' << n << ',' << r << ",copy," << copy.back() << '\n'
                        << t.name << ',' << n << ',' << r << ",run," << run.back() << '\n';
            }
            const Summary s = summarize(run), k = summarize(copy);
            const bool ok = error <= kMaxNmse && same;
            all_ok = all_ok && ok;
            std::printf("%-10s %5d %6d %9.3f %9.3f %9.3f %9.3f %10.3f %9.2e  %s\n", t.name.c_str(), n,
                        reps, s.p50, s.p95, k.p50, k.p95, s.p50 - k.p50, error,
                        ok ? "ok" : same ? "WRONG RESULT" : "NOT REPEATABLE");
            if (t.remote) {
                const Summary g = summarize(gpu), q = summarize(quant), wl = summarize(wall);
                worker_rows.push_back({n, wl, q, g});
            }
            std::fflush(stdout);
        }
    }
    std::printf("\ncompute ms = p50 of the run minus p50 of a copy of the same bytes\n");
    if (!worker_rows.empty()) {
        std::printf("\nmeasured on the worker, medians, no network:\n%5s %10s %10s %10s %10s %10s %10s\n",
                    "cols", "total ms", "p95 ms", "quant ms", "gpu ms", "GB/s", "TFLOP/s");
        for (const auto& r : worker_rows) {
            std::printf("%5d %10.3f %10.3f %10.3f ", r.cols, r.wall.p50, r.wall.p95, r.quant.p50);
            if (r.gpu.p50 > 0)
                std::printf("%10.3f %10.1f %10.2f\n", r.gpu.p50, double(w.size()) / r.gpu.p50 / 1e6,
                            2.0 * double(dim) * double(dim) * r.cols / r.gpu.p50 / 1e9);
            else
                std::printf("%10s %10s %10s\n", "n/a", "n/a", "n/a");
        }
        std::printf("GB/s = one pass over the weights per graph; meaningful for 1 column\n");
    }
    std::printf("RESULT=%s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
