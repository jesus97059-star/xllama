# ADI phase 1: remote matrix multiplication

The Minisforum sends an activation block to the Xbox, the Xbox multiplies it by a
resident Q4_K matrix on its GPU, and the Minisforum checks and times the result.

| Part | File |
| --- | --- |
| Worker | `src/bridge/adi_worker.cpp`, launched by `LocalState\adi-worker.flag` |
| Peer allow-list for llama.cpp RPC | `patches/0010-adi-rpc-allowed-peer.patch` |
| Client | `adi/client/adi_matmul.cpp` |
| CPU stand-in for the console | `adi/host-worker/main.cpp` |
| Start and stop the console worker | `adi/adi-worker.sh` |
| Package build on GitHub | `.github/workflows/adi-build.yml` |

The package installs as **ADI Worker** (`JesusMarquez.ADIWorker`), a separate app beside
xllama. RPC has no encryption: use it only on the home network, never forward the port.
The worker accepts one IPv4 address. An IPv4 allow-list is not authentication.

## Build and test on the PC

    git submodule update --init --depth 1 llama.cpp
    ./scripts/apply-llama-patches.sh
    cmake -S adi -B build-adi
    cmake --build build-adi -j6
    ./build-adi/adi-host-worker "127.0.0.1 50052" &
    ./build-adi/adi-matmul --worker 127.0.0.1 --threads 6
    kill %1

`RESULT=PASS` requires finite output, normalized error of at most 5e-4 against ggml's CPU
kernels, and identical bytes on every repetition.

## Status

The remote matmul ran correctly on an Xbox Series X on 2026-12-28.
The worker-side timer was tested on Linux with a CPU worker only, where GPU time is n/a.

To undo everything, delete this directory and uninstall ADI Worker from Dev Home.
