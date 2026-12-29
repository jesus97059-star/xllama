// SPDX-License-Identifier: MIT
#ifdef XLLAMA_USE_LLAMA

    #include "adi_worker.h"

    #include "ggml-backend-impl.h"
    #include "ggml-rpc.h"
    #include "ggml-rpc/transport.h"

    #include <algorithm>
    #include <array>
    #include <charconv>
    #include <chrono>

namespace xllama::adi {

namespace {

// A view of another device that differs only in its name and default buffer type.
struct View {
    ggml_backend_dev_t base;
    ggml_backend_buffer_type_t buft;
    const char* name;
};

// One worker per process and one serving thread, so the last graph's times are plain globals.
GraphTimesFn times_fn = nullptr;
ggml_status (*base_graph_compute)(ggml_backend_t, ggml_cgraph*) = nullptr;
std::uint64_t last_wall_ns = 0;
GraphTimes last_times;

ggml_status timed_graph_compute(ggml_backend_t backend, ggml_cgraph* graph) {
    const auto t0 = std::chrono::steady_clock::now();
    const ggml_status status = base_graph_compute(backend, graph);
    last_wall_ns = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                  std::chrono::steady_clock::now() - t0)
                                                  .count());
    last_times = times_fn ? times_fn() : GraphTimes{};
    return status;
}

const View& view(ggml_backend_dev_t dev) {
    return *static_cast<const View*>(dev->context);
}

const char* view_name(ggml_backend_dev_t dev) {
    return view(dev).name;
}
const char* view_description(ggml_backend_dev_t dev) {
    return ggml_backend_dev_description(view(dev).base);
}
void view_memory(ggml_backend_dev_t dev, std::size_t* free, std::size_t* total) {
    ggml_backend_dev_memory(view(dev).base, free, total);
}
// free = wall ns; total = quantization ns << 32 | GPU ns, each capped at 32 bits.
void timer_memory(ggml_backend_dev_t, std::size_t* free, std::size_t* total) {
    static_assert(sizeof(std::size_t) == 8, "the timer packs two values into one size_t");
    const auto cap = [](std::uint64_t ns) { return std::min<std::uint64_t>(ns, 0xffffffffu); };
    *free = last_wall_ns;
    *total = cap(last_times.quant_ns) << 32 | cap(last_times.gpu_ns);
}
enum ggml_backend_dev_type view_type(ggml_backend_dev_t dev) {
    return ggml_backend_dev_type(view(dev).base);
}
void view_props(ggml_backend_dev_t dev, ggml_backend_dev_props* props) {
    ggml_backend_dev_get_props(view(dev).base, props);
    props->name = view(dev).name;
}
ggml_backend_t view_init(ggml_backend_dev_t dev, const char* params) {
    ggml_backend_t backend = ggml_backend_dev_init(view(dev).base, params);
    if (backend) {
        backend->device = dev; // the RPC server asks the backend's device for its buffer type
        if (backend->iface.graph_compute != timed_graph_compute) {
            base_graph_compute = backend->iface.graph_compute;
            backend->iface.graph_compute = timed_graph_compute;
        }
    }
    return backend;
}
ggml_backend_buffer_type_t view_buft(ggml_backend_dev_t dev) {
    return view(dev).buft;
}
bool view_supports_op(ggml_backend_dev_t dev, const ggml_tensor* op) {
    return ggml_backend_dev_supports_op(view(dev).base, op);
}
bool view_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return ggml_backend_dev_supports_buft(view(dev).base, buft);
}

ggml_backend_device make_device(View& v) {
    ggml_backend_device dev{};
    dev.iface.get_name = view_name;
    dev.iface.get_description = view_description;
    dev.iface.get_memory = view_memory;
    dev.iface.get_type = view_type;
    dev.iface.get_props = view_props;
    dev.iface.init_backend = view_init;
    dev.iface.get_buffer_type = view_buft;
    dev.iface.supports_op = view_supports_op;
    dev.iface.supports_buft = view_supports_buft;
    dev.reg = ggml_backend_dev_backend_reg(v.base);
    dev.context = &v;
    return dev;
}

std::string_view next_token(std::string_view& text) {
    constexpr std::string_view kSpace = " \t\r\n";
    const auto begin = text.find_first_not_of(kSpace);
    if (begin == std::string_view::npos) {
        text = {};
        return {};
    }
    const auto end = text.find_first_of(kSpace, begin);
    const auto token = text.substr(begin, end == std::string_view::npos ? end : end - begin);
    text = end == std::string_view::npos ? std::string_view{} : text.substr(end);
    return token;
}

bool parse_number(std::string_view s, unsigned max, unsigned* out) {
    const auto r = std::from_chars(s.data(), s.data() + s.size(), *out);
    return !s.empty() && r.ec == std::errc{} && r.ptr == s.data() + s.size() && *out <= max;
}

bool valid_ipv4(std::string_view s) {
    for (int i = 0; i < 4; ++i) {
        const auto dot = s.find('.');
        if ((i < 3) == (dot == std::string_view::npos))
            return false;
        unsigned octet = 0;
        if (!parse_number(s.substr(0, dot), 255, &octet))
            return false;
        if (i == 0 && octet == 0)
            return false; // 0.0.0.0 would read as "anyone"
        s = i < 3 ? s.substr(dot + 1) : std::string_view{};
    }
    return true;
}

} // namespace

std::optional<WorkerConfig> parse_worker_config(std::string_view text) {
    WorkerConfig config;
    const auto peer = next_token(text);
    const auto port = next_token(text);
    if (!valid_ipv4(peer) || !next_token(text).empty())
        return std::nullopt;
    config.allowed_peer = std::string(peer);
    if (!port.empty()) {
        unsigned value = 0;
        if (!parse_number(port, 65535, &value) || value < 1024)
            return std::nullopt;
        config.port = static_cast<std::uint16_t>(value);
    }
    return config;
}

void serve(const WorkerConfig& config, ggml_backend_dev_t dev, ggml_backend_buffer_type_t weights,
           ggml_backend_buffer_type_t work, GraphTimesFn times, const char* cache_dir) {
    // One D3D12 buffer is only guaranteed up to 2 GiB; the client splits larger models.
    weights->iface.get_max_size = [](ggml_backend_buffer_type_t) { return std::size_t(1) << 30; };
    if (!rpc_transport_set_allowed_peer(config.allowed_peer.c_str()))
        return;
    times_fn = times;
    View weights_view{dev, weights, "ADI_Weights"};
    View work_view{dev, work, "ADI_Work"};
    ggml_backend_device weights_dev = make_device(weights_view);
    ggml_backend_device work_dev = make_device(work_view);
    View timer_view{dev, work, "ADI_Timer"};
    ggml_backend_device timer_dev = make_device(timer_view);
    timer_dev.iface.get_memory = timer_memory;
    std::array<ggml_backend_dev_t, 3> devices{&weights_dev, &work_dev, &timer_dev};
    const std::string endpoint = "0.0.0.0:" + std::to_string(config.port);
    ggml_backend_rpc_start_server(endpoint.c_str(), cache_dir, /*n_threads=*/4,
                                  devices.size(), devices.data());
}

} // namespace xllama::adi

#endif // XLLAMA_USE_LLAMA
