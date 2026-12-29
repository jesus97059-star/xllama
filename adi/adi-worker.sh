#!/usr/bin/env bash
# Starts or stops the ADI worker on the console.
#   adi-worker.sh start          allow this PC, launch the worker, wait until it listens
#   adi-worker.sh start --fast   same, with xllama's opt-in prompt kernels (four columns
#                                per group, GPU quantization), which are off by default
#   adi-worker.sh stop
#   adi-worker.sh log     print the worker's log lines
# Needs XBOX_IP, XBOX_USER and XBOX_PASS. The app must be installed, set to Game in
# Dev Home, and launched once before the first start.
set -euo pipefail
: "${XBOX_IP:?}" "${XBOX_USER:?}" "${XBOX_PASS:?}"
export XLLAMA_APP_ID=JesusMarquez.ADIWorker
PORT="${ADI_PORT:-50052}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
deploy="$root/scripts/deploy.sh"

listening() { timeout 2 bash -c ": </dev/tcp/$XBOX_IP/$PORT" 2>/dev/null; }

case "${1:-}" in
start)
	columns=1 quant=0
	case "${2:-}" in
	"") ;;
	--fast) columns=4 quant=1 ;;
	*) echo "error: unknown option $2" >&2; exit 2 ;;
	esac
	me="$(ip -4 route get "$XBOX_IP" | sed -n 's/.* src \([0-9.]*\).*/\1/p')"
	[[ -n "$me" ]] || { echo "error: cannot find this PC's address" >&2; exit 1; }
	pfn="$("$deploy" pfn)"
	tmp="$(mktemp -d)"
	trap 'rm -rf "$tmp"' EXIT
	printf '%s %s\n' "$me" "$PORT" >"$tmp/adi-worker.flag"
	"$deploy" stop-app "$pfn" || true
	# Both files persist on the console, so every start writes both values.
	printf '%s\n' "$columns" >"$tmp/d3d12-prefill-columns.txt"
	printf '%s\n' "$quant" >"$tmp/d3d12-gpu-quant.txt"
	for f in d3d12-prefill-columns.txt d3d12-gpu-quant.txt adi-worker.flag; do
		"$deploy" upload-file "$tmp/$f" "$pfn" "" "$f"
	done
	"$deploy" start-app "$pfn"
	for _ in $(seq 1 30); do
		if listening; then
			echo "ADI worker is listening on $XBOX_IP:$PORT for $me only"
			exit 0
		fi
		sleep 1
	done
	echo "error: the worker did not start; its log:" >&2
	"$deploy" get-log "$pfn" | grep -aE '\[adi\]|d3d12|RPC' | tail -20 >&2 || true
	exit 1
	;;
stop) "$deploy" stop-app "$("$deploy" pfn)" ;;
log) "$deploy" get-log "$("$deploy" pfn)" | grep -aE '\[adi\]|d3d12|RPC|client connection|Client connection|Refused' | tail -40 ;;
*) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
