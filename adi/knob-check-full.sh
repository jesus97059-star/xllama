#!/usr/bin/env bash
# Checks that xllama's opt-in D3D12 options do not degrade a model's answers.
#   knob-check-full.sh [model]        default: qwen25-coder-1.5b (must be on the console)
# Needs XBOX_IP, XBOX_USER, XBOX_PASS, g++ and python3.
#
# The console reads 14 fixed pieces of this repository (prose and code) three ways and
# saves the model's scores for the next token at every 3rd position:
#   cpu     console CPU only, the reference
#   normal  GPU, every option at its default
#   all     GPU, every option on
# Each text is read in blocks (the prompt path) and one token at a time (the generation
# path). GPU and CPU never agree exactly, so `normal` sets the size of an ordinary
# difference. Limits, from xllama's ADR 0010, for each path:
#   - mean KL divergence from the CPU: `all` at most 1.95 times `normal`
#   - picking the CPU's token: `all` at most 1 point less often than `normal`
# PASS: the 95% upper bound (bootstrap over texts) is inside both limits.
# FAIL: the 95% lower bound is outside one. Otherwise UNDECIDED.
# ADR 0010 takes a host CPU as the ordinary difference; this takes the `normal` arm.
# An interrupted run continues where it stopped: run the same command again.
# Every option is set back to its default at the end.
set -euo pipefail
: "${XBOX_IP:?}" "${XBOX_USER:?}" "${XBOX_PASS:?}"
export XLLAMA_APP_ID="${XLLAMA_APP_ID:-JesusMarquez.ADIWorker}"
model="${1:-qwen25-coder-1.5b}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
deploy="$root/scripts/deploy.sh"
out="$(cd "$root/.." && pwd)/results/check-full-$model"
mkdir -p "$out"
rows="$out/rows.txt" # path text positions kl_normal kl_all same_normal same_all only_normal only_all
touch "$rows"
tmp="$(mktemp -d "$out/tmp.XXXXXX")" # up to about 1 GB while it runs

names=(prefill_columns gpu_quant bias_add rope segment swiglu) # as the log prints them
texts=(docs/architecture.md docs/privacy.md docs/reuse-in-a-game.md docs/training-architecture.md
	docs/model-selection.md docs/ssd-inference-assessment.md docs/positioning.md docs/floppylm.md
	src/bridge/chat_markdown.cpp src/bridge/api_ollama.cpp src/bridge/asr.cpp
	scripts/compile-shaders.py scripts/replay-moe-cache.py scripts/scout-desk.py)
settings=(logits_model.txt logits_gpu_layers.txt logits_ubatch.txt logits_ctx.txt logits_stride.txt)
dumps=(logits.flag logits.done logits.bin logits.bin.json logits.bin.positions.bin logits.bin.positions.json)

cat >"$tmp/compare.cpp" <<'P'
// compare VOCAB CPU NORMAL ALL : raw float32 rows, one per position
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
int main(int argc, char** argv) {
    const size_t v = std::strtoul(argv[1], nullptr, 10);
    double kl[2] = {0, 0};
    size_t same[2] = {0, 0}, only[2] = {0, 0}, n = 0;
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
            only[0] += arg[0] == arg[1] && arg[0] != arg[2];
            only[1] += arg[0] == arg[2] && arg[0] != arg[1];
            ++n;
        }
    }
    if (n == 0) { std::puts("error: nothing to compare"); return 2; }
    std::printf("%zu %.9g %.9g %zu %zu %zu %zu\n", n, kl[0], kl[1], same[0], same[1], only[0], only[1]);
    return 0;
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

run() { # label gpu_layers ubatch textfile knobs...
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
	"$deploy" upload-file "$prompt" "$pfn" "" prompt.txt >/dev/null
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
	"$deploy" fetch-file "$pfn" logits.bin.positions.json "$tmp/$label.json" >/dev/null
}

total=$((2 * ${#texts[@]}))
n=0
for path in blocks single; do
	ubatch=512
	[[ "$path" == blocks ]] || ubatch=1
	for source in "${texts[@]}"; do
		n=$((n + 1))
		if grep -q "^$path $source " "$rows"; then continue; fi
		echo "--- $n of $total: $path $source"
		python3 -c 'import sys; sys.stdout.buffer.write(open(sys.argv[1], encoding="utf-8").read()[1500:6500].encode())' \
			"$root/$source" >"$tmp/text.txt"
		run cpu 0 "$ubatch" "$tmp/text.txt" 1 0 0 0 0 0
		run normal 99 "$ubatch" "$tmp/text.txt" 1 0 0 0 0 0
		run all 99 "$ubatch" "$tmp/text.txt" 4 1 1 1 1 1
		vocab="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["vocab_size"])' "$tmp/cpu.json")"
		row="$("$tmp/compare" "$vocab" "$tmp/cpu.bin" "$tmp/normal.bin" "$tmp/all.bin")" || fail "$row"
		echo "$path $source $row" >>"$rows"
		rm -f "$tmp"/{cpu,normal,all}.bin
	done
done

echo
python3 - "$rows" <<'P' | tee "$out/verdict.txt"
import random, sys
data = [l.split() for l in open(sys.argv[1]) if l.strip()]
result = "PASS"
for path, title in (("blocks", "Reading in blocks (prompt path)"), ("single", "One token at a time (generation path)")):
    r = [tuple(map(float, d[2:])) for d in data if d[0] == path]
    def stats(rs):
        n, k0, k1, s0, s1 = (sum(x[i] for x in rs) for i in range(5))
        return k1 / k0 if k0 else (1.0 if not k1 else float("inf")), 100 * (s0 - s1) / n
    rng = random.Random(1)
    boot = [stats(rng.choices(r, k=len(r))) for _ in range(5000)]
    lo, hi = zip(*((sorted(b[i] for b in boot)[250], sorted(b[i] for b in boot)[4749]) for i in (0, 1)))
    ratio, lost = stats(r)
    n = sum(x[0] for x in r)
    v = "PASS" if hi[0] <= 1.95 and hi[1] <= 1.0 else "FAIL" if lo[0] > 1.95 or lo[1] > 1.0 else "UNDECIDED"
    if v == "FAIL" or (v == "UNDECIDED" and result == "PASS"):
        result = v
    print(f"{title}: {n:.0f} positions in {len(r)} texts")
    print(f"  same token as CPU: normal {100*sum(x[3] for x in r)/n:.2f}%  all {100*sum(x[4] for x in r)/n:.2f}%")
    print(f"  points lost: {lost:.2f}  (bounds {lo[1]:.2f} to {hi[1]:.2f}, limit 1.00)")
    print(f"  difference ratio: {ratio:.3f}  (bounds {lo[0]:.3f} to {hi[0]:.3f}, limit 1.95)")
    print(f"  only normal matched the CPU: {sum(x[5] for x in r):.0f}, only all matched: {sum(x[6] for x in r):.0f}")
    print(f"  {v}")
print(f"RESULT={result}")
P
echo "results: $out"
