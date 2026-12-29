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

## Local service

    cmake -S adi -B build-adi
    cmake --build build-adi --target llama-server -j6
    ./adi/adi-service.sh start

`adi-service.sh` serves Qwen3-Coder 30B on this PC alone, at `http://127.0.0.1:11500/v1`
with an OpenAI-compatible API, as model `adi-code`. The engine is the llama-server of the
same pinned llama.cpp. It does not use the Xbox, change Ollama or start with the PC.
`adi/exam-ollama.py --service` asks it the coding exam.

## Mixtures of experts

Models such as Qwen3-Coder 30B also split. The attention matrices of the worker's layers go
to the console's GPU, and their experts to memory that its CPU reads. `--no-repack` keeps
this PC's part mapped from the file, so the system can reclaim it.

## Status

The remote matmul ran correctly on an Xbox Series X on 2026-12-28.
The layer split ran correctly on the console on 2026-12-29, with models of 1.5B, 7B and 14B.
Qwen3-Coder 30B with 9 layers on the console was 22% slower than this PC alone and narrowly
failed the answer check (93.98% against 94%), so the service does not split it.

To undo everything, delete this directory and uninstall ADI Worker from Dev Home.

## One model per job

`adi-models.sh` runs two models and a router in front of them. Programs that use Ollama's API
point at `http://127.0.0.1:11436` instead and keep asking for the models they know:

| Asked for | Answered by |
| --- | --- |
| qwen3, qwen2.5, llama3.1, phi3.5, mistral, selene-mini, qwen2.5-coder, qwen3-coder, deepseek-coder, deepseek-r1 | Qwen3-Coder 30B in 3 bits, 13 of 48 layers on the Xbox |
| embeddings, images and any other model | Ollama, unchanged |

Everyday questions also get a rule to answer briefly (`ADI_BRIEF=no` in `adi-router.service` removes it).

The model is `UD-Q3_K_XL` from unsloth, 13.8 GB, in `~/Ari-Distributed-Intelligence/models`. On 2026-12-29 it
passed 9 of the 10 exam questions (the 7B passes 3) and took 10 GB of this PC. Its service may never use
more than 14 GB. `ADI_MODEL=7b adi/adi-models.sh install` goes back to the 7B.

With `ADI_CODE_ON=pc adi/adi-models.sh install`, the coding models are answered by Qwen3-Coder 30B on
this PC instead, which also steps in when the Xbox is off or the text exceeds its 8192-token context.
It takes about 19 GB: on a desktop PC with 28 GB it froze the whole session, so it is off.

```bash
adi/adi-models.sh install   # once
adi/adi-models.sh xbox      # after each console restart
adi/adi-models.sh test
adi/adi-models.sh uninstall # undo
```
