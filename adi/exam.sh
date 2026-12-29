#!/usr/bin/env bash
# Asks a split model every question in adi/exam/ and shows the answers as they are written.
#   exam.sh MODEL.gguf [layers on the Xbox, default 26]
# Needs XBOX_IP, XBOX_USER, XBOX_PASS. The answers' code is never run, only saved.
set -euo pipefail
: "${XBOX_IP:?}" "${XBOX_USER:?}" "${XBOX_PASS:?}"
model="${1:?usage: exam.sh MODEL.gguf [layers]}"
layers="${2:-26}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="$(cd "$root/.." && pwd)/results/exam-$layers-$(date +%Y%m%d-%H%M%S).txt"
"$root/adi/adi-worker.sh" start >/dev/null
questions=()
for q in "$root"/adi/exam/*.txt; do questions+=(--chat "$q"); done
"$root/build-adi/adi-split" --model "$model" --worker "$XBOX_IP" --layers "$layers" --threads 8 \
	--predict 1500 "${questions[@]}" 2>"$out.err" | tee "$out" || {
	tail -5 "$out.err"
	exit 1
}
echo
echo "saved: $out"
