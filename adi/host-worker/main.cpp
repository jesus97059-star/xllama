// Runs the worker code on a PC, to test the client and the protocol without a console.
// Usage: adi-host-worker "<allowed peer ipv4> [port]" [cache dir]
//
// The "GPU" is simulated with the rules that matter for placement on the console: its
// weight memory is not host-visible, and it accepts only the operations that read weights
// there, plus normalization, ROPE and SwiGLU. The arithmetic is ggml's CPU code.
#include "adi_composite.h"
#include "adi_worker.h"

#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace {

ggml_backend_buffer_type weights_buft; // the CPU buffer type, reported as not host-visible
ggml_backend_device gpu_dev;
unsigned long long gpu_parts = 0, gpu_ops = 0;
const int n_threads = std::clamp(int(std::thread::hardware_concurrency()) / 2, 1, 6);

ggml_backend_dev_t cpu_dev() {
    return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
}

ggml_backend_buffer_t weights_alloc(ggml_backend_buffer_type_t buft, std::size_t size) {
    ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    if (b)
        b->buft = buft;
    return b;
}

bool in_weights(const ggml_tensor* t) {
    const ggml_backend_buffer_t b = t->view_src ? t->view_src->buffer : t->buffer;
    return b && b->buft == &weights_buft;
}

bool gpu_supports(ggml_backend_dev_t, const ggml_tensor* op) {
    if (ggml_is_empty(op))
        return false;
    const auto flat = [](const ggml_tensor* t) { return t->ne[2] == 1 && t->ne[3] == 1; };
    switch (op->op) {
    case GGML_OP_MUL_MAT:
        return in_weights(op->src[0]) && !in_weights(op->src[1]) &&
               ggml_is_quantized(op->src[0]->type) && flat(op->src[0]) && flat(op->src[1]);
    case GGML_OP_ADD:
    case GGML_OP_MUL:
        return in_weights(op->src[1]) && !in_weights(op->src[0]) && flat(op->src[0]);
    case GGML_OP_RMS_NORM:
    case GGML_OP_GLU:
        return !in_weights(op->src[0]) && flat(op->src[0]);
    case GGML_OP_ROPE:
        return !in_weights(op->src[0]);
    default:
        return false;
    }
}

ggml_status (*cpu_compute)(ggml_backend_t, ggml_cgraph*) = nullptr;
ggml_status gpu_compute(ggml_backend_t backend, ggml_cgraph* graph) {
    ++gpu_parts;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor* node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW ||
            node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE ||
            !(node->flags & GGML_TENSOR_FLAG_COMPUTE))
            continue;
        if (!gpu_supports(nullptr, node))
            GGML_ABORT("%s (%s) given to the GPU, which declines it", ggml_op_desc(node), node->name);
        ++gpu_ops;
    }
    const ggml_status status = cpu_compute(backend, graph);
    static const char* fault = std::getenv("ADI_SIM_FAULT"); // scales one result, to test --check
    if (fault)
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            ggml_tensor* node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_MUL_MAT && std::strstr(node->src[0]->name, "ffn_down"))
                for (std::int64_t k = 0; k < ggml_nelements(node); ++k)
                    static_cast<float*>(node->data)[k] *= float(std::atof(fault));
        }
    return status;
}

ggml_backend_t gpu_init(ggml_backend_dev_t dev, const char* params) {
    ggml_backend_t b = ggml_backend_dev_init(cpu_dev(), params);
    b->device = dev;
    ggml_backend_cpu_set_n_threads(b, n_threads);
    cpu_compute = b->iface.graph_compute;
    b->iface.graph_compute = gpu_compute;
    return b;
}

} // namespace

int main(int argc, char** argv) {
    const auto config = xllama::adi::parse_worker_config(argc >= 2 ? argv[1] : "");
    if (!config || argc > 3) {
        std::fprintf(stderr, "usage: %s \"<allowed peer ipv4> [port >= 1024]\" [cache dir]\n",
                     argv[0]);
        return 2;
    }
    weights_buft = *ggml_backend_cpu_buffer_type();
    weights_buft.iface.get_name = [](ggml_backend_buffer_type_t) { return "Sim_Weights"; };
    weights_buft.iface.alloc_buffer = weights_alloc;
    weights_buft.iface.is_host = [](ggml_backend_buffer_type_t) { return false; };
    weights_buft.device = &gpu_dev;
    gpu_dev = *cpu_dev();
    gpu_dev.iface.init_backend = gpu_init;
    gpu_dev.iface.supports_op = gpu_supports;
    gpu_dev.iface.supports_buft = [](ggml_backend_dev_t, ggml_backend_buffer_type_t b) {
        return b == &weights_buft || b == ggml_backend_cpu_buffer_type();
    };
    ggml_backend_dev_t dev = xllama::adi::composite_device(&gpu_dev, n_threads);
    xllama::adi::serve(
        *config, dev, &weights_buft, ggml_backend_cpu_buffer_type(),
        [] {
            // Stands in for the console's timer: the last graph's GPU parts, then operations,
            // one per millisecond.
            xllama::adi::GraphTimes t{gpu_parts * 1000000, gpu_ops * 1000000};
            gpu_parts = gpu_ops = 0;
            return t;
        },
        argc == 3 ? argv[2] : nullptr);
    return 1;
}
