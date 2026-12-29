#!/usr/bin/env bash
# Checks that xllama's opt-in D3D12 options do not degrade a model's answers.
#   knob-check.sh [model]        default: qwen25-coder-1.5b (must be on the console)
# Needs XBOX_IP, XBOX_USER, XBOX_PASS, g++ and python3.
#
# The console reads the same texts three ways and saves the model's scores for the next
# token at every 3rd position:
#   cpu     console CPU only, the reference
#   normal  GPU, every option at its default
#   all     GPU, every option on
# Each text is read in blocks (the prompt path) and one token at a time (the generation
# path). GPU and CPU never agree exactly, so `normal` sets the size of an ordinary
# difference. PASS, for each path: `all` differs from the CPU by at most 1.95 times what
# `normal` does (mean KL divergence, xllama's ADR 0010 ratio) and picks the CPU's token
# at most 2 points less often. This is a smaller sample than ADR 0010 asks for.
# Every option is set back to its default at the end.
set -euo pipefail
: "${XBOX_IP:?}" "${XBOX_USER:?}" "${XBOX_PASS:?}"
export XLLAMA_APP_ID="${XLLAMA_APP_ID:-JesusMarquez.ADIWorker}"
model="${1:-qwen25-coder-1.5b}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
deploy="$root/scripts/deploy.sh"
out="$(cd "$root/.." && pwd)/results/check-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"
tmp="$(mktemp -d "$out/tmp.XXXXXX")" # up to about 1 GB while it runs

names=(prefill_columns gpu_quant bias_add rope segment swiglu) # as the log prints them
prompts=(standard-512 spec-code-edit long-1k)
settings=(logits_model.txt logits_gpu_layers.txt logits_ubatch.txt logits_ctx.txt logits_stride.txt)
dumps=(logits.flag logits.done logits.bin logits.bin.json logits.bin.positions.bin logits.bin.positions.json)

cat >"$tmp/compare.cpp" <<'P'
// compare VOCAB (CPU NORMAL ALL)... : raw float32 rows, one per position
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
int main(int argc, char** argv) {
    const size_t v = std::strtoul(argv[1], nullptr, 10);
    double kl[2] = {0, 0};
    size_t same[2] = {0, 0}, n = 0;
    for (int a = 2; a + 2 < argc; a += 3) {
        std::ifstream f[3];
        for (int k = 0; k < 3; ++k) f[k].open(argv[a + k], std::ios::binary);
        std::vector<float> x[3] = {std::vector<float>(v), std::vector<float>(v), std::vector<float>(v)};
        for (;;) {
            int got = 0;
            for (int k = 0; k < 3; ++k) {
                f[k].read(reinterpret_cast<char*>(x[k].data()), std::streamsize(v * 4));
                if (f[k].gcount() == std::streamsize(v * 4)) ++got;
                else if (f[k].gcount() != 0) { std::puts("error: incomplete file"); return 2; }
            }
            if (got == 0) break;
            if (got != 3) { std::puts("error: files have different lengths"); return 2; }
            double top[3], logz[3];
            size_t arg[3];
            for (int k = 0; k < 3; ++k) {
                for (float y : x[k]) if (!std::isfinite(y)) { std::puts("error: a score is not finite"); return 2; }
                arg[k] = size_t(std::max_element(x[k].begin(), x[k].end()) - x[k].begin());
                top[k] = x[k][arg[k]];
                double s = 0;
                for (float y : x[k]) s += std::exp(y - top[k]);
                logz[k] = std::log(s);
            }
            for (int k = 1; k < 3; ++k) {
                double d = 0;
                for (size_t i = 0; i < v; ++i) {
                    const double p = x[0][i] - top[0] - logz[0];
                    d += std::exp(p) * (p - (x[k][i] - top[k] - logz[k]));
                }
                kl[k - 1] += std::max(d, 0.0);
                same[k - 1] += arg[0] == arg[k];
            }
            ++n;
        }
    }
    if (n == 0) { std::puts("error: nothing to compare"); return 2; }
    const double t0 = 100.0 * double(same[0]) / double(n), t1 = 100.0 * double(same[1]) / double(n);
    const bool ok = kl[1] <= 1.95 * kl[0] + 1e-9 * double(n) && t1 >= t0 - 2.0;
    std::printf("%zu positions\n", n);
    std::printf("  normal  difference %.6f   same token as CPU %.1f%%\n", kl[0] / double(n), t0);
    std::printf("  all     difference %.6f   same token as CPU %.1f%%\n", kl[1] / double(n), t1);
    std::printf("  %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
P
g++ -O2 -std=c++17 -o "$tmp/compare" "$tmp/compare.cpp"

pfn="$("$deploy" pfn)"
put() { # name value
	printf '%s' "$2" >"$tmp/put"
	"$deploy" upload-file "$tmp/put" "$pfn" "" "$1" >/dev/null
}
remove() {
	local f
	for f in "$@"; do "$deploy" delete-file "$pfn" "$f" >/dev/null 2>&1 || true; done
}
set_knobs() {
	local i=0 v
	for v in "$@"; do
		put "d3d12-${names[$i]//_/-}.txt" "$v"
		i=$((i + 1))
	done
}
had_prompt=0
if "$deploy" fetch-file "$pfn" prompt.txt "$tmp/prompt.before" >/dev/null 2>&1; then had_prompt=1; fi
finish() {
	local rc=$?
	trap - EXIT
	"$deploy" stop-app "$pfn" >/dev/null 2>&1 || true
	set_knobs 1 0 0 0 0 0 || echo "warning: could not restore the default options" >&2
	remove "${settings[@]}" "${dumps[@]}"
	if ((had_prompt)); then
		"$deploy" upload-file "$tmp/prompt.before" "$pfn" "" prompt.txt >/dev/null || true
	else
		remove prompt.txt
	fi
	rm -rf "$tmp"
	exit "$rc"
}
trap finish EXIT

fail() {
	echo "RESULT=ERROR $1" >&2
	cp "$tmp/log" "$out/failed.log" 2>/dev/null || true
	exit 2
}

run() { # label gpu_layers ubatch prompt knobs...
	local label="$1" layers="$2" ubatch="$3" prompt="$4" i=0 v got waited=0
	shift 4
	echo "==> $label"
	"$deploy" stop-app "$pfn" >/dev/null 2>&1 || true
	remove "${dumps[@]}"
	if "$deploy" fetch-file "$pfn" logits.done "$tmp/stale" >/dev/null 2>&1; then
		fail "an old result is still on the console"
	fi
	set_knobs "$@"
	put logits_model.txt "$model"
	put logits_gpu_layers.txt "$layers"
	put logits_ubatch.txt "$ubatch"
	put logits_ctx.txt 4096
	put logits_stride.txt 3
	"$deploy" upload-file "$root/bench/prompts/$prompt.txt" "$pfn" "" prompt.txt >/dev/null
	put logits.flag go
	"$deploy" restart-app "$pfn" >/dev/null
	until "$deploy" fetch-file "$pfn" logits.done "$tmp/done" >/dev/null 2>&1; do
		if ((waited >= 400)); then
			"$deploy" get-log "$pfn" >"$tmp/log" || true
			fail "$label did not finish"
		fi
		sleep 4
		waited=$((waited + 4))
	done
	"$deploy" get-log "$pfn" >"$tmp/log"
	[[ "$(cat "$tmp/done")" == ok ]] || fail "$label failed on the console"
	got="$(grep -aoE 'logits: requested_gpu_layers=.*' "$tmp/log" | tail -1 | tr -d '\r')"
	echo "    ${got#logits: }"
	if ((layers == 0)); then
		[[ "$got" == *" resolved_gpu_layers=0 "* ]] || fail "$label did not run on the CPU"
	else
		[[ "$got" != *" resolved_gpu_layers=0 "* ]] || fail "$label did not run on the GPU"
		for v in "$@"; do
			got="$(grep -aoE "d3d12: ${names[$i]}=[0-9]+" "$tmp/log" | tail -1 | sed 's/.*=//')"
			[[ "$got" == "$v" ]] || fail "$label: ${names[$i]}=${got:-?}, wanted $v"
			i=$((i + 1))
		done
	fi
	"$deploy" fetch-file "$pfn" logits.bin.positions.bin "$tmp/$label.bin" >/dev/null
	"$deploy" fetch-file "$pfn" logits.bin.positions.json "$out/$label.json" >/dev/null
}

verdict=PASS
for path in blocks single; do
	ubatch=512
	[[ "$path" == blocks ]] || ubatch=1
	files=()
	for prompt in "${prompts[@]}"; do
		run "$path-$prompt-cpu" 0 "$ubatch" "$prompt" 1 0 0 0 0 0
		run "$path-$prompt-normal" 99 "$ubatch" "$prompt" 1 0 0 0 0 0
		run "$path-$prompt-all" 99 "$ubatch" "$prompt" 4 1 1 1 1 1
		for arm in cpu normal all; do files+=("$tmp/$path-$prompt-$arm.bin"); done
	done
	vocab="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["vocab_size"])' \
		"$out/$path-${prompts[0]}-cpu.json")"
	rc=0
	"$tmp/compare" "$vocab" "${files[@]}" >"$out/$path.txt" || rc=$?
	((rc < 2)) || fail "$(cat "$out/$path.txt")"
	((rc == 0)) || verdict=FAIL
	rm -f "${files[@]}"
done

echo
echo "Reading in blocks (prompt path): $(cat "$out/blocks.txt")"
echo "One token at a time (generation path): $(cat "$out/single.txt")"
echo "RESULT=$verdict"
echo "results: $out"
[[ "$verdict" == PASS ]]
