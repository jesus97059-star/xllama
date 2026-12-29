#!/usr/bin/env bash
# Starts or stops the ADI worker on the console.
#   adi-worker.sh start          allow this PC, launch the worker, wait until it listens
#   adi-worker.sh start --plain  same, with xllama's opt-in GPU options off; matmul tests
#                                only, because whole layers need them on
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
	columns=4 on=1
	case "${2:-}" in
	"") ;;
	--plain) columns=1 on=0 ;;
	*) echo "error: unknown option $2" >&2; exit 2 ;;
	esac
	me="$(ip -4 route get "$XBOX_IP" | sed -n 's/.* src \([0-9.]*\).*/\1/p')"
	[[ -n "$me" ]] || { echo "error: cannot find this PC's address" >&2; exit 1; }
	pfn="$("$deploy" pfn)"
	tmp="$(mktemp -d)"
	trap 'rm -rf "$tmp"' EXIT
	printf '%s %s\n' "$me" "$PORT" >"$tmp/adi-worker.flag"
	"$deploy" stop-app "$pfn" || true
	# These files persist on the console, so every start writes all of them.
	printf '%s\n' "$columns" >"$tmp/d3d12-prefill-columns.txt"
	for option in gpu-quant bias-add rope segment swiglu; do
		printf '%s\n' "$on" >"$tmp/d3d12-$option.txt"
	done
	# The flag goes last: it is what makes the app start as a worker.
	for f in "$tmp"/d3d12-*.txt "$tmp/adi-worker.flag"; do
		"$deploy" upload-file "$f" "$pfn" "" "$(basename "$f")"
	done
	# GNOME Settings open on its Wi-Fi page scans every 15 s, which stalls each token up to 200 ms.
	if pgrep -f '^([^ ]*/)?gnome-control-center' >/dev/null; then
		echo "warning: GNOME Settings is open; close it, its Wi-Fi scans slow ADI down" >&2
	fi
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
