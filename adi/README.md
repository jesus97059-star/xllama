# ADI: one model split between a PC and an Xbox

The PC runs the first layers of a model and its output, the Xbox runs the last layers and
holds their weights and conversation memory. Each token crosses the network once.

| Part | File |
| --- | --- |
| Worker | `src/bridge/adi_worker.cpp`, launched by `LocalState\adi-worker.flag` |
| Whole layers on the console's GPU and CPU | `src/bridge/adi_composite.cpp` |
| Peer allow-list for llama.cpp RPC | `patches/0010-adi-rpc-allowed-peer.patch` |
| Shared worker memory and safe weight cache | `patches/0011-adi-rpc-shared-worker-memory.patch` |
| Split-model client | `adi/client/adi_split.cpp` |
| Matmul client (phase 1) | `adi/client/adi_matmul.cpp` |
| Stand-in for the console | `adi/host-worker/main.cpp` |
| Start and stop the console worker | `adi/adi-worker.sh` |
| Speed and answer checks of the GPU options | `adi/knob-sweep.sh`, `adi/knob-check.sh`, `adi/knob-check-full.sh` |
| Package build on GitHub | `.github/workflows/adi-build.yml` |

The package installs as **ADI Worker** (`JesusMarquez.ADIWorker`), a separate app beside
xllama. RPC has no encryption: use it only on the home network, never forward the port.
The worker accepts one IPv4 address. An IPv4 allow-list is not authentication.

The worker keeps a copy of each weight matrix in `LocalState\adi-cache`, about 3.2 GB for
20 layers of a 7B model, so a model crosses the network only the first time. Uninstalling
the app removes it.

## Build and test on the PC

    git submodule update --init --depth 1 llama.cpp
    ./scripts/apply-llama-patches.sh
    cmake -S adi -B build-adi
    cmake --build build-adi -j6
    ./build-adi/adi-host-worker "127.0.0.1 50052" &
    ./build-adi/adi-matmul --worker 127.0.0.1 --threads 6
    ./build-adi/adi-split --model MODEL.gguf --worker 127.0.0.1 --layers 14 \
        --check bench/prompts/standard-512.txt --prompt bench/prompts/short-32.txt
    kill %1

`adi-matmul` prints `RESULT=PASS` for finite output, normalized error of at most 5e-4
against ggml's CPU kernels, and identical bytes on every repetition.
`adi-split --check` compares the split model's next-token scores with the same model on the
PC's CPU. It passes with a mean KL divergence of at most 0.009555 and the same token in at
least 94% of positions, both in blocks and one token at a time.

## Status

The remote matmul ran correctly on an Xbox Series X on 2026-12-28.
The layer split ran on Linux with the stand-in only, not yet on the console.

To undo everything, delete this directory and uninstall ADI Worker from Dev Home.
