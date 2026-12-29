// SPDX-License-Identifier: MIT
#ifdef XLLAMA_USE_LLAMA

    #include "adi_composite.h"

    #include "ggml-backend-impl.h"
    #include "ggml-cpu.h"
    #include "ggml-impl.h"

namespace xllama::adi {

namespace {

struct Composite {
    ggml_backend_dev_t gpu = nullptr;
    int n_threads = 1;
};
Composite composite;

struct Streams {
    ggml_backend_t gpu = nullptr;
    ggml_backend_t cpu = nullptr;
    ggml_threadpool_t pool = nullptr;

    // On the first graph: the RPC server creates one backend per device it serves, and
    // only one of them computes.
    bool open() {
        if (pool)
            return true;
        if (!gpu)
            gpu = ggml_backend_dev_init(composite.gpu, nullptr);
        if (!cpu)
            cpu = ggml_backend_cpu_init();
        if (!gpu || !cpu)
            return false;
        // Without a pool, ggml-cpu starts and joins its threads on every part of every graph.
        ggml_threadpool_params p = ggml_threadpool_params_default(composite.n_threads);
        pool = ggml_threadpool_new(&p);
        if (!pool)
            return false;
        ggml_backend_cpu_set_n_threads(cpu, composite.n_threads);
        ggml_backend_cpu_set_threadpool(cpu, pool);
        return true;
    }
    ~Streams() {
        if (gpu)
            ggml_backend_free(gpu);
        if (cpu)
            ggml_backend_free(cpu);
        if (pool)
            ggml_threadpool_free(pool);
    }
};

bool host_visible(const ggml_tensor* t) {
    const ggml_backend_buffer_t b = t->view_src ? t->view_src->buffer : t->buffer;
    return b && ggml_backend_buffer_is_host(b);
}

bool cpu_can_run(const ggml_tensor* node) {
    if (!host_visible(node))
        return false;
    for (const ggml_tensor* src : node->src)
        if (src && !host_visible(src))
            return false;
    return true;
}

// Operations that only describe memory; they stay with whatever surrounds them.
bool is_layout(const ggml_tensor* node) {
    switch (node->op) {
    case GGML_OP_NONE:
    case GGML_OP_RESHAPE:
    case GGML_OP_VIEW:
    case GGML_OP_PERMUTE:
    case GGML_OP_TRANSPOSE:
        return true;
    default:
        return false;
    }
}

const char* backend_name(ggml_backend_t) {
    return "ADI_Composite";
}

void backend_free(ggml_backend_t backend) {
    delete static_cast<Streams*>(backend->context);
    delete backend;
}

ggml_status backend_graph_compute(ggml_backend_t backend, ggml_cgraph* graph) {
    Streams& s = *static_cast<Streams*>(backend->context);
    if (!s.open()) {
        GGML_LOG_ERROR("[adi] the GPU or CPU backend could not start\n");
        return GGML_STATUS_FAILED;
    }
    const int n = ggml_graph_n_nodes(graph);
    int begin = 0;
    ggml_backend_t current = nullptr;
    const auto run = [&](int end) {
        if (!current)
            return GGML_STATUS_SUCCESS; // nothing but layout operations
        ggml_cgraph part = ggml_graph_view(graph, begin, end);
        return ggml_backend_graph_compute(current, &part);
    };
    for (int i = 0; i < n; ++i) {
        const ggml_tensor* node = ggml_graph_node(graph, i);
        if (is_layout(node) || !(node->flags & GGML_TENSOR_FLAG_COMPUTE))
            continue;
        if (ggml_is_empty(node)) {
            // The last layer of a block nobody reads from: no rows, which the GPU declines.
            const ggml_status status = run(i);
            if (status != GGML_STATUS_SUCCESS)
                return status;
            current = nullptr;
            begin = i + 1;
            continue;
        }
        ggml_backend_t next = s.cpu;
        if (ggml_backend_dev_supports_op(composite.gpu, node)) {
            next = s.gpu;
        } else if (!cpu_can_run(node)) {
            GGML_LOG_ERROR("[adi] no processor here can run %s (%s): a tensor it reads is in GPU "
                           "memory and the GPU declines the operation\n",
                           ggml_op_desc(node), node->name);
            return GGML_STATUS_FAILED;
        }
        if (next == current)
            continue;
        if (current) {
            const ggml_status status = run(i);
            if (status != GGML_STATUS_SUCCESS)
                return status;
            begin = i;
        }
        current = next;
    }
    return run(n);
}

ggml_guid_t backend_guid() {
    static ggml_guid guid = {0x41, 0x44, 0x49, 0x2d, 0x63, 0x6f, 0x6d, 0x70,
                             0x6f, 0x73, 0x69, 0x74, 0x65, 0x2d, 0x30, 0x31};
    return &guid;
}

ggml_backend_t dev_init(ggml_backend_dev_t dev, const char*) {
    ggml_backend_i iface{};
    iface.get_name = backend_name;
    iface.free = backend_free;
    iface.graph_compute = backend_graph_compute;
    return new ggml_backend{backend_guid(), iface, dev, new Streams};
}

const char* dev_name(ggml_backend_dev_t) {
    return "ADI_Composite";
}
const char* dev_description(ggml_backend_dev_t) {
    return ggml_backend_dev_description(composite.gpu);
}
void dev_memory(ggml_backend_dev_t, std::size_t* free, std::size_t* total) {
    ggml_backend_dev_memory(composite.gpu, free, total);
}
enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) {
    return ggml_backend_dev_type(composite.gpu);
}
void dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props* props) {
    ggml_backend_dev_get_props(composite.gpu, props);
    props->name = dev_name(dev);
}
ggml_backend_buffer_type_t dev_buft(ggml_backend_dev_t) {
    return ggml_backend_dev_buffer_type(composite.gpu);
}
bool dev_supports_op(ggml_backend_dev_t, const ggml_tensor* op) {
    return is_layout(op) || ggml_backend_dev_supports_op(composite.gpu, op) || cpu_can_run(op);
}
bool dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return ggml_backend_dev_supports_buft(composite.gpu, buft);
}

} // namespace

ggml_backend_dev_t composite_device(ggml_backend_dev_t gpu, int n_threads) {
    static ggml_backend_device dev{};
    composite = {gpu, n_threads < 1 ? 1 : n_threads};
    dev.iface.get_name = dev_name;
    dev.iface.get_description = dev_description;
    dev.iface.get_memory = dev_memory;
    dev.iface.get_type = dev_type;
    dev.iface.get_props = dev_props;
    dev.iface.init_backend = dev_init;
    dev.iface.get_buffer_type = dev_buft;
    dev.iface.supports_op = dev_supports_op;
    dev.iface.supports_buft = dev_supports_buft;
    // The RPC server configures threads through the registry, which would be the GPU's.
    dev.reg = nullptr;
    return &dev;
}

} // namespace xllama::adi

#endif // XLLAMA_USE_LLAMA
