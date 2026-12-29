#!/usr/bin/env bash
# Measures one model on the console with xllama's opt-in D3D12 options, added one at a
# time, and prints a table. A configuration counts only if the console's log confirms it.
#   knob-sweep.sh [model]        default: qwen25-coder-1.5b (must be on the console)
# Needs XBOX_IP, XBOX_USER, XBOX_PASS. Speed only: it does not check the model's answers.
# Every option is set back to its default at the end.
set -euo pipefail
: "${XBOX_IP:?}" "${XBOX_USER:?}" "${XBOX_PASS:?}"
export XLLAMA_APP_ID="${XLLAMA_APP_ID:-JesusMarquez.ADIWorker}"
model="${1:-qwen25-coder-1.5b}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
deploy="$root/scripts/deploy.sh"
out="$(cd "$root/.." && pwd)/results/sweep-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"
tmp="$(mktemp -d)"
pfn="$("$deploy" pfn)"

names=(prefill_columns gpu_quant bias_add rope segment swiglu) # as the log prints them
defaults="1 0 0 0 0 0"
#        label          values, in the order of `names`
configs=("normal        1 0 0 0 0 0"
	"fast          4 1 0 0 0 0"
	"+bias         4 1 1 0 0 0"
	"+rope         4 1 1 1 0 0"
	"+segment      4 1 1 1 1 0"
	"+swiglu       4 1 1 1 1 1")

set_knobs() {
	local i=0 v
	for v in "$@"; do
		local file="d3d12-${names[$i]//_/-}.txt"
		printf '%s\n' "$v" >"$tmp/$file"
		"$deploy" upload-file "$tmp/$file" "$pfn" "" "$file" >/dev/null
		i=$((i + 1))
	done
}
finish() {
	local rc=$?
	trap - EXIT
	# shellcheck disable=SC2086
	set_knobs $defaults || echo "warning: could not restore the default options" >&2
	rm -rf "$tmp"
	exit "$rc"
}
trap finish EXIT

# The last run's log must show every requested value.
confirmed() {
	local i=0 v got
	"$deploy" get-log "$pfn" >"$tmp/log"
	for v in "$@"; do
		got="$(grep -aoE "d3d12: ${names[$i]}=[0-9]+" "$tmp/log" | tail -1 | sed 's/.*=//')"
		[[ "$got" == "$v" ]] || {
			echo "    not active: ${names[$i]}=${got:-?}, wanted $v"
			return 1
		}
		i=$((i + 1))
	done
}

for prompt in standard-512 long-1k; do
	n=0
	for config in "${configs[@]}"; do
		# shellcheck disable=SC2086
		set -- $config
		label="$1"; shift
		n=$((n + 1))
		csv="$out/$prompt-$n-$label.csv"
		echo "==> $prompt $label"
		set_knobs "$@"
		if ! "$root/scripts/bench-xbox-ort.sh" "$model" --hardware xbox-series-x --gpu-layers 99 \
			--ctx 4096 --n-predict 128 --ignore-eog --runs 4 \
			--prompt "$root/bench/prompts/$prompt.txt" --out "$csv" >"$csv.log" 2>&1; then
			echo "    failed, last lines of $csv.log:"
			tail -3 "$csv.log" | sed 's/^/    /'
			rm -f "$csv"
			continue
		fi
		confirmed "$@" || mv "$csv" "$csv.unconfirmed"
	done
done

echo
python3 - "$out" <<'P'
import csv, glob, os, statistics as st, sys
for prompt in ("standard-512", "long-1k"):
    print(f"{prompt:14}{'prompt tok/s':>14}{'gen tok/s':>12}{'GPU submissions/token':>24}")
    for f in sorted(glob.glob(os.path.join(sys.argv[1], prompt + "-*.csv"))):
        rows = list(csv.DictReader(open(f)))
        if not rows:
            continue
        med = lambda k: st.median(float(r[k]) for r in rows)
        sub = float(rows[0]["d3d12_decode_submissions"]) / 128
        label = os.path.basename(f)[len(prompt) + 3:-4]
        print(f"  {label:12}{med('prompt_tok_s'):14.1f}{med('decode_tok_s'):12.2f}{sub:24.0f}   ({rows[0]['n_prompt_tok']} prompt tokens)")
P
echo "results: $out"
