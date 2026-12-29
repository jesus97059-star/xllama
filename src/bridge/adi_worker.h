// SPDX-License-Identifier: MIT
// ADI (Ari Distributed Intelligence) remote worker: serves one ggml device over llama.cpp RPC.
#pragma once

#include "ggml-backend.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace xllama::adi {

constexpr std::uint16_t kDefaultPort = 50052;

struct WorkerConfig {
    std::string allowed_peer; // the only IPv4 address that may connect
    std::uint16_t port = kDefaultPort;
};

// Parses "<ipv4> [port]". Anything else is refused: the worker never listens
// without an explicit peer, because llama.cpp RPC has no authentication.
std::optional<WorkerConfig> parse_worker_config(std::string_view text);

// Time spent inside the last graph, in nanoseconds; 0 = not measured.
struct GraphTimes {
    std::uint64_t gpu_ns = 0;   // GPU timestamps
    std::uint64_t quant_ns = 0; // CPU quantization of the activations
};

// Called after every graph, on the serving thread.
using GraphTimesFn = GraphTimes (*)();

// Serves `dev` as three RPC devices that share its compute:
//   device 0 allocates in `weights` (matrices that stay resident)
//   device 1 allocates in `work` (activations, results) and runs the graphs
//   device 2 computes nothing: its memory query returns the last graph's times, so
//            timing needs no protocol change (see adi_unpack_times in the client)
// `cache_dir` (optional) keeps a copy of each large weight, so a model is sent once.
// RPC's allocation message carries no usage, so the client states the placement
// by choosing the device. Blocks; returns only if the server cannot run.
void serve(const WorkerConfig& config, ggml_backend_dev_t dev, ggml_backend_buffer_type_t weights,
           ggml_backend_buffer_type_t work, GraphTimesFn times = nullptr,
           const char* cache_dir = nullptr);

} // namespace xllama::adi
