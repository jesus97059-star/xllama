// Shared by the ADI clients: worker checks, worker timers and small helpers.
#pragma once

#include "ggml-rpc.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

[[noreturn]] inline void fail(const std::string& why) {
    std::fprintf(stderr, "error: %s\n", why.c_str());
    std::exit(1);
}

inline double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct Summary {
    double min = 0, p50 = 0, p95 = 0, max = 0;
};

inline Summary summarize(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const auto at = [&](double q) { return v[std::size_t(std::ceil(q * double(v.size()))) - 1]; };
    return {v.front(), at(0.50), at(0.95), v.back()};
}

// llama.cpp aborts the process when a worker cannot be reached or drops the connection.
// This check turns the two common cases into a message.
inline void check_worker(const std::string& endpoint) {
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

inline WorkerTimes adi_unpack_times(const std::string& endpoint) {
    std::size_t wall = 0, packed = 0;
    ggml_backend_rpc_get_device_memory(endpoint.c_str(), 2, &wall, &packed);
    return {double(wall) / 1e6, double(packed >> 32) / 1e6, double(packed & 0xffffffffu) / 1e6};
}
