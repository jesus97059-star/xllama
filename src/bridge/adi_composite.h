// SPDX-License-Identifier: MIT
// ADI composite device: runs whole layers by splitting each graph between a GPU device and
// the CPU, so a remote client needs one round trip per graph instead of one per operation.
#pragma once

#include "ggml-backend.h"

namespace xllama::adi {

// Every tensor of a graph must already be placed in a buffer the GPU device accepts.
// Operations the GPU device declines run on the CPU, which reads only host-visible buffers.
// Nothing is copied: both sides work on the same memory. One composite per process.
ggml_backend_dev_t composite_device(ggml_backend_dev_t gpu, int n_threads);

} // namespace xllama::adi
