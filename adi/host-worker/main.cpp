// Runs the worker code on a PC with the CPU backend, to test the client and the protocol
// without a console. Usage: adi-host-worker "<allowed peer ipv4> [port]"
#include "adi_worker.h"

#include <cstdio>

int main(int argc, char** argv) {
    const auto config = xllama::adi::parse_worker_config(argc == 2 ? argv[1] : "");
    if (!config) {
        std::fprintf(stderr, "usage: %s \"<allowed peer ipv4> [port >= 1024]\"\n", argv[0]);
        return 2;
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    xllama::adi::serve(*config, dev, buft, buft);
    return 1;
}
