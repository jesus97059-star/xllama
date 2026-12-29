// ADI phase 2: one model split by layers between this PC and a worker.
//
// This PC runs the first layers and the output; the worker runs the last --layers layers
// and holds their weights and conversation memory. Each token crosses the network once.
#include "adi_client.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include <cstring>
#include <fstream>
#include <iterator>
#include <thread>

namespace {

struct Options {
    std::string model, endpoint, prompt_file = "";
    std::vector<std::string> check_files, chat_files;
    int layers = 0, predict = 128, ctx = 4096, threads = 8, limit = 0;
    bool local_gpu = false, ignore_eog = false, no_repack = false;
};

// Limits for --check, from xllama's ADR 0010 measurements with Qwen2.5-Coder 1.5B: two CPUs
// differ by 0.0049 on average, and a GPU may differ 1.95 times as much.
constexpr double kMaxKl = 1.95 * 0.0049;
constexpr double kMinSameToken = 0.94;

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        fail("cannot read " + path);
    return {std::istreambuf_iterator<char>(f), {}};
}

Options parse(int argc, char** argv) {
    Options o;
    const auto usage = [&] {
        std::fprintf(
            stderr,
            "usage: %s --model FILE.gguf [--worker IP[:PORT] --layers N] [options]\n"
            "  --layers N        layers on the worker; without --worker everything runs here\n"
            "  --prompt FILE     text to continue\n"
            "  --chat FILE       ask the question in FILE and print the answer live; repeatable\n"
            "  --predict N       tokens to generate (default 128)\n"
            "  --ignore-eog      do not stop at the end of the answer (for timing)\n"
            "  --check FILE      compare the split model with this PC's CPU on FILE; repeatable\n"
            "  --limit N         use only the first N tokens of each --check file\n"
            "  --ctx N           context size (default 4096)\n"
            "  --threads N       CPU threads (default 8)\n"
            "  --no-repack       read weights from the file as they are: less memory, maybe slower\n"
            "  --local-gpu       run this PC's layers on its GPU (needs a Vulkan build)\n",
            argv[0]);
        std::exit(2);
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--local-gpu") {
            o.local_gpu = true;
            continue;
        }
        if (a == "--ignore-eog") {
            o.ignore_eog = true;
            continue;
        }
        if (a == "--no-repack") {
            o.no_repack = true;
            continue;
        }
        if (i + 1 >= argc)
            usage();
        const char* v = argv[++i];
        if (a == "--model")
            o.model = v;
        else if (a == "--worker")
            o.endpoint = v;
        else if (a == "--layers")
            o.layers = std::atoi(v);
        else if (a == "--prompt")
            o.prompt_file = v;
        else if (a == "--chat")
            o.chat_files.push_back(v);
        else if (a == "--predict")
            o.predict = std::atoi(v);
        else if (a == "--check")
            o.check_files.push_back(v);
        else if (a == "--limit")
            o.limit = std::atoi(v);
        else if (a == "--ctx")
            o.ctx = std::atoi(v);
        else if (a == "--threads")
            o.threads = std::atoi(v);
        else
            usage();
    }
    if (o.model.empty() || o.endpoint.empty() != (o.layers == 0) || o.layers < 0 ||
        o.predict < 1 || o.ctx < 64 || o.threads < 1 || o.limit < 0 ||
        (o.prompt_file.empty() && o.check_files.empty() && o.chat_files.empty()))
        usage();
    if (!o.endpoint.empty() && o.endpoint.find(':') == std::string::npos)
        o.endpoint += ":50052";
    return o;
}

ggml_backend_dev_t find_local_gpu() {
    for (std::size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU)
            return dev;
    }
    fail("--local-gpu: this build finds no GPU on this PC");
}

struct Shape {
    int layers = 0;
    bool experts = false; // mixture of experts
};

Shape read_shape(const std::string& path) {
    gguf_context_ptr g(gguf_init_from_file(path.c_str(), {true, nullptr}));
    const auto find = [&](const std::string& name) {
        return g ? gguf_find_key(g.get(), name.c_str()) : -1;
    };
    const auto arch_key = find("general.architecture");
    if (arch_key < 0)
        fail(path + " is not a readable GGUF model");
    const std::string arch = gguf_get_val_str(g.get(), arch_key);
    const auto layers = find(arch + ".block_count"), experts = find(arch + ".expert_count");
    if (layers < 0)
        fail(path + " does not say how many layers it has");
    return {int(gguf_get_val_u32(g.get(), layers)),
            experts >= 0 && gguf_get_val_u32(g.get(), experts) > 0};
}

llama_model_ptr load_cpu(const Options& o) {
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t none[] = {nullptr};
    mp.devices = none;
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false; // ggml's reference kernels, not repacked weights
    llama_model_ptr m(llama_model_load_from_file(o.model.c_str(), mp));
    if (!m)
        fail("cannot load " + o.model);
    return m;
}

llama_model_ptr load_split(const Options& o, ggml_backend_dev_t gpu, ggml_backend_reg_t worker) {
    const Shape shape = read_shape(o.model);
    const int total = shape.layers;
    if (o.layers > total)
        fail("the model has only " + std::to_string(total) + " layers");
    llama_model_params mp = llama_model_default_params();
    std::vector<ggml_backend_dev_t> devices;
    std::vector<float> split(llama_max_devices(), 0.0f);
    std::vector<std::string> patterns;
    std::vector<llama_model_tensor_buft_override> overrides;
    patterns.reserve(std::size_t(total) + 1); // the overrides keep pointers into it
    if (gpu) {
        split[devices.size()] = float(total - o.layers);
        devices.push_back(gpu);
    }
    if (worker) {
        // llama.cpp gives the last layers and the output to the last device.
        split[devices.size()] = float(o.layers + 1);
        devices.push_back(ggml_backend_reg_dev_get(worker, 1));
        // GPU memory. The rest of the worker's layers stays in memory its CPU also reads:
        // of a mixture of experts, the GPU can run only the attention matrices and the two
        // layer norms, and the CPU runs the few experts each token needs.
        const std::string on_gpu =
            shape.experts ? "\\.(attn_(q|k|v|output|norm)|ffn_norm)\\." : "\\.";
        for (int i = total - o.layers; i < total; ++i) {
            patterns.push_back("^blk\\." + std::to_string(i) + on_gpu);
            overrides.push_back({patterns.back().c_str(),
                                 ggml_backend_rpc_buffer_type(o.endpoint.c_str(), 0)});
        }
        // The output stays here: its result is 40 times larger than its input.
        patterns.push_back("^(output|output_norm|token_embd)\\.");
        overrides.push_back({patterns.back().c_str(),
                             gpu ? ggml_backend_dev_buffer_type(gpu) : ggml_backend_cpu_buffer_type()});
    } else if (gpu) {
        split[0] = 1.0f;
    }
    overrides.push_back({nullptr, nullptr});
    devices.push_back(nullptr);
    mp.devices = devices.data();
    mp.tensor_split = split.data();
    mp.tensor_buft_overrides = overrides.data();
    mp.use_extra_bufts = !o.no_repack;
    mp.n_gpu_layers = gpu ? total + 1 : worker ? o.layers + 1 : 0;
    llama_model_ptr m(llama_model_load_from_file(o.model.c_str(), mp));
    if (!m)
        fail("cannot load " + o.model);
    return m;
}

llama_context_ptr make_context(llama_model* model, const Options& o, int ubatch, int outputs) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = std::uint32_t(o.ctx);
    cp.n_batch = std::uint32_t(ubatch);
    cp.n_ubatch = std::uint32_t(ubatch);
    cp.n_outputs_max = std::uint32_t(outputs);
    cp.n_threads = cp.n_threads_batch = o.threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    if (!ctx)
        fail("cannot create a context");
    return ctx;
}

std::vector<llama_token> tokenize(const llama_vocab* vocab, const std::string& text,
                                  bool parse_special = false) {
    if (llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_NONE) { // synthetic test models
        std::vector<llama_token> t;
        for (const unsigned char c : text)
            t.push_back((t.empty() ? 7 : t.back() * 31 + c) % llama_vocab_n_tokens(vocab));
        return t;
    }
    std::vector<llama_token> t(text.size() + 8);
    const int n = llama_tokenize(vocab, text.data(), int(text.size()), t.data(), int(t.size()),
                                 true, parse_special);
    if (n < 0)
        fail("cannot tokenize the text");
    t.resize(std::size_t(n));
    return t;
}

std::string piece(const llama_vocab* vocab, llama_token t) {
    if (llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_NONE)
        return "<" + std::to_string(t) + ">";
    char buf[256];
    const int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, false);
    return n > 0 ? std::string(buf, std::size_t(n)) : "";
}

// Reads tokens in blocks of `ubatch`; calls on_logits(position, logits) for the kept ones.
template <typename Keep, typename OnLogits>
void read_tokens(llama_context* ctx, const std::vector<llama_token>& tokens, int ubatch, Keep keep,
                 OnLogits on_logits) {
    llama_batch batch = llama_batch_init(ubatch, 0, 1);
    for (int off = 0; off < int(tokens.size()); off += ubatch) {
        const int n = std::min(ubatch, int(tokens.size()) - off);
        batch.n_tokens = n;
        for (int i = 0; i < n; ++i) {
            batch.token[i] = tokens[std::size_t(off + i)];
            batch.pos[i] = off + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = keep(off + i);
        }
        if (llama_decode(ctx, batch) != 0)
            fail("the model could not read the text");
        for (int i = 0; i < n; ++i)
            if (batch.logits[i])
                on_logits(off + i, llama_get_logits_ith(ctx, i));
    }
    llama_batch_free(batch);
}

struct Difference {
    double kl = 0;
    long same = 0, n = 0;
};

void compare(const float* ref, const float* got, int n_vocab, Difference& d) {
    const auto stats = [&](const float* x, int* arg, double* log_sum) {
        *arg = int(std::max_element(x, x + n_vocab) - x);
        double s = 0;
        for (int i = 0; i < n_vocab; ++i) {
            if (!std::isfinite(x[i]))
                fail("a score is not a finite number");
            s += std::exp(double(x[i]) - x[*arg]);
        }
        *log_sum = std::log(s) + x[*arg];
    };
    int a = 0, b = 0;
    double la = 0, lb = 0, kl = 0;
    stats(ref, &a, &la);
    stats(got, &b, &lb);
    for (int i = 0; i < n_vocab; ++i) {
        const double p = ref[i] - la;
        kl += std::exp(p) * (p - (got[i] - lb));
    }
    d.kl += std::max(kl, 0.0);
    d.same += a == b;
    ++d.n;
}

constexpr int kStride = 3;
constexpr int kCheckUbatch[] = {512, 1};

// Calls on_logits(row, logits) for every checked position of one text.
template <typename OnLogits>
void read_checked(const Options& o, llama_model* model, const std::string& file, int ubatch,
                  OnLogits on_logits) {
    auto tokens = tokenize(llama_model_get_vocab(model), read_file(file));
    tokens.resize(std::min({tokens.size(), std::size_t(o.ctx),
                            o.limit ? std::size_t(o.limit) : tokens.size()}));
    llama_context_ptr ctx = make_context(model, o, ubatch, ubatch / kStride + 1);
    std::size_t row = 0;
    read_tokens(ctx.get(), tokens, ubatch, [](int pos) { return (pos + 1) % kStride == 0; },
                [&](int, const float* x) { on_logits(row++, x); });
}

using Scores = std::vector<std::vector<float>>; // per block size and text

// Before the split model is loaded, so that a large model is never in memory twice.
Scores reference_scores(const Options& o) {
    Scores all;
    if (o.check_files.empty())
        return all;
    llama_model_ptr model = load_cpu(o);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    for (const int ubatch : kCheckUbatch)
        for (const auto& file : o.check_files) {
            all.emplace_back();
            read_checked(o, model.get(), file, ubatch, [&](std::size_t, const float* x) {
                all.back().insert(all.back().end(), x, x + n_vocab);
            });
        }
    return all;
}

bool check(const Options& o, llama_model* split, const Scores& reference) {
    const auto n_vocab = std::size_t(llama_vocab_n_tokens(llama_model_get_vocab(split)));
    bool ok = true;
    std::size_t part = 0;
    for (const int ubatch : kCheckUbatch) {
        Difference d;
        for (const auto& file : o.check_files) {
            const auto& scores = reference[part++];
            read_checked(o, split, file, ubatch, [&](std::size_t row, const float* x) {
                compare(scores.data() + row * n_vocab, x, int(n_vocab), d);
            });
        }
        if (d.n == 0)
            fail("nothing to check: the texts are too short");
        const double kl = d.kl / double(d.n), same = double(d.same) / double(d.n);
        const bool pass = kl <= kMaxKl && same >= kMinSameToken;
        ok = ok && pass;
        std::printf("check %-22s %5ld positions  difference %.6f (limit %.6f)  same token %.1f%% "
                    "(limit %.0f%%)  %s\n",
                    ubatch == 1 ? "one token at a time:" : "in blocks:", d.n, kl, kMaxKl,
                    100 * same, 100 * kMinSameToken, pass ? "PASS" : "FAIL");
        std::fflush(stdout);
    }
    return ok;
}

void generate(const Options& o, llama_model* model) {
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const auto tokens = tokenize(vocab, read_file(o.prompt_file));
    constexpr int kTimed = 32; // extra tokens, generated only to read the worker's timer
    if (tokens.empty() || int(tokens.size()) + o.predict + kTimed > o.ctx)
        fail("the prompt is empty or does not fit the context");
    llama_context_ptr ctx = make_context(model, o, 512, 1);
    const auto pick = [&](const float* x) { return llama_token(std::max_element(x, x + n_vocab) - x); };
    const int last = int(tokens.size()) - 1;
    llama_token next = 0;
    // One untimed pass: the first graph also builds and caches state on both machines.
    for (int pass = 0; pass < 2; ++pass) {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        const auto t0 = std::chrono::steady_clock::now();
        read_tokens(ctx.get(), tokens, 512, [&](int pos) { return pos == last; },
                    [&](int, const float* x) { next = pick(x); });
        const double ms = ms_since(t0);
        if (pass == 1)
            std::printf("prompt      %6zu tokens  %8.0f ms  %7.1f tok/s\n", tokens.size(), ms,
                        double(tokens.size()) * 1e3 / ms);
    }
    std::string text;
    std::vector<double> step;
    const auto advance = [&] {
        if (llama_decode(ctx.get(), llama_batch_get_one(&next, 1)) != 0)
            fail("generation failed");
        next = pick(llama_get_logits_ith(ctx.get(), -1));
    };
    for (int i = 0; i < o.predict; ++i) {
        if (!o.ignore_eog && llama_vocab_is_eog(vocab, next))
            break;
        text += piece(vocab, next);
        const auto t0 = std::chrono::steady_clock::now();
        advance();
        step.push_back(ms_since(t0));
    }
    if (!step.empty()) {
        double sum = 0;
        for (const double x : step)
            sum += x;
        const Summary s = summarize(step);
        std::printf("generation  %6zu tokens  %8.0f ms  %7.2f tok/s   per token: p50 %.1f ms, "
                    "p95 %.1f ms, max %.1f ms\n",
                    step.size(), sum, double(step.size()) * 1e3 / sum, s.p50, s.p95, s.max);
        if (!o.endpoint.empty()) {
            std::vector<double> wall, quant, gpu, all;
            for (int i = 0; i < kTimed; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                advance();
                all.push_back(ms_since(t0));
                const WorkerTimes t = adi_unpack_times(o.endpoint);
                wall.push_back(t.wall_ms);
                quant.push_back(t.quant_ms);
                gpu.push_back(t.gpu_ms);
            }
            const double total = summarize(all).p50, remote = summarize(wall).p50;
            std::printf("one token   p50 of %d: %.1f ms total = %.1f ms on the worker (GPU %.1f ms, "
                        "quantization %.1f ms) + %.1f ms on this PC and the network\n",
                        kTimed, total, remote, summarize(gpu).p50, summarize(quant).p50,
                        total - remote);
        }
    }
    std::printf("\n%s\n", text.c_str());
}

// Wraps a question in the model's own conversation format.
std::string chat_text(const llama_model* model, const std::string& question) {
    const char* tmpl = llama_model_chat_template(model, nullptr);
    if (!tmpl) {
        // Some repackaged GGUF files drop the template; ChatML is safe if its marker is a token.
        if (tokenize(llama_model_get_vocab(model), "<|im_start|>", true).size() != 1)
            fail("this model file has no conversation format");
        tmpl = "chatml";
    }
    const llama_chat_message messages[] = {{"system", "You are a helpful assistant."},
                                           {"user", question.c_str()}};
    std::string text(question.size() * 2 + 1024, '\0');
    const int n = llama_chat_apply_template(tmpl, messages, 2, true, text.data(), int(text.size()));
    if (n < 0 || n > int(text.size()))
        fail("the model's conversation format is not supported");
    text.resize(std::size_t(n));
    return text;
}

void chat(const Options& o, llama_model* model) {
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    llama_context_ptr ctx = make_context(model, o, 512, 1);
    const auto pick = [&](const float* x) { return llama_token(std::max_element(x, x + n_vocab) - x); };
    for (const auto& file : o.chat_files) {
        std::string question = read_file(file);
        question.erase(question.find_last_not_of("\r\n ") + 1);
        const auto tokens = tokenize(vocab, chat_text(model, question), true);
        if (int(tokens.size()) + o.predict > o.ctx)
            fail(file + " does not fit the context");
        std::printf("\n##### %s\n\n%s\n\n----- answer\n\n",
                    file.substr(file.find_last_of('/') + 1).c_str(), question.c_str());
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        const int last = int(tokens.size()) - 1;
        llama_token next = 0;
        read_tokens(ctx.get(), tokens, 512, [&](int pos) { return pos == last; },
                    [&](int, const float* x) { next = pick(x); });
        const auto t0 = std::chrono::steady_clock::now();
        int n = 0;
        for (; n < o.predict && !llama_vocab_is_eog(vocab, next); ++n) {
            std::fputs(piece(vocab, next).c_str(), stdout);
            std::fflush(stdout);
            if (llama_decode(ctx.get(), llama_batch_get_one(&next, 1)) != 0)
                fail("generation failed");
            next = pick(llama_get_logits_ith(ctx.get(), -1));
        }
        const double ms = ms_since(t0);
        std::printf("\n\n----- %d tokens, %.1f tok/s%s\n", n, n * 1e3 / ms,
                    n == o.predict ? ", CUT at the token limit" : "");
        std::fflush(stdout);
    }
}

} // namespace

int main(int argc, char** argv) {
    const Options o = parse(argc, argv);
    llama_log_set(
        [](ggml_log_level level, const char* text, void*) {
            if (level == GGML_LOG_LEVEL_ERROR || std::strstr(text, "model buffer size") ||
                std::strstr(text, "KV buffer size"))
                std::fputs(text, stderr);
        },
        nullptr);
    llama_backend_init();
    // Before the worker is added, so that it cannot be mistaken for this PC's GPU.
    ggml_backend_dev_t gpu = o.local_gpu ? find_local_gpu() : nullptr;
    ggml_backend_reg_t worker = nullptr;
    if (!o.endpoint.empty()) {
        check_worker(o.endpoint);
        worker = ggml_backend_rpc_add_server(o.endpoint.c_str());
        if (!worker || ggml_backend_reg_dev_count(worker) != 3)
            fail("this worker is from another build: install the matching ADI Worker");
    }
    const Scores reference = reference_scores(o);
    const auto t0 = std::chrono::steady_clock::now();
    llama_model_ptr model = load_split(o, gpu, worker);
    std::printf("%s: %d of %d layers on the worker, loaded in %.1f s\n", o.model.c_str(), o.layers,
                llama_model_n_layer(model.get()), ms_since(t0) / 1e3);
    std::fflush(stdout);
    const bool ok = o.check_files.empty() || check(o, model.get(), reference);
    if (!o.prompt_file.empty())
        generate(o, model.get());
    if (!o.chat_files.empty())
        chat(o, model.get());
    if (!o.check_files.empty())
        std::printf("RESULT=%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
