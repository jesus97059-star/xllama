#!/usr/bin/env bash
# ADI's local service: Qwen3-Coder 30B on this PC, with an OpenAI-compatible API.
#
#   adi-service.sh start      load the model and wait until it answers
#   adi-service.sh stop       stop it
#   adi-service.sh status     show whether it answers and what memory it uses
#   adi-service.sh log        show its last messages
#
# API: http://127.0.0.1:11500/v1, model name adi-code. It listens on this PC only.
# It reads the model file that Ollama downloaded and changes nothing in Ollama. It does not
# start by itself with the PC. Settings, as environment variables of `start`:
#   ADI_MODEL (qwen3-coder:30b, or a .gguf path)  ADI_PORT (11500)  ADI_CTX (16384)
#   ADI_THREADS (6)
set -euo pipefail
unit=adi-service
port="${ADI_PORT:-11500}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
server="$root/build-adi/bin/llama-server"

answers() { curl -fsS -m 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; }
running() { systemctl --user is-active --quiet "$unit"; }

case "${1:-}" in
start)
	if running; then
		echo "ADI is already running"
		exit 0
	fi
	[[ -x "$server" ]] || {
		echo "error: build llama-server first (see adi/README.md)" >&2
		exit 1
	}
	if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
		echo "error: another program already uses port $port; set ADI_PORT" >&2
		exit 1
	fi
	model="${ADI_MODEL:-qwen3-coder:30b}"
	if [[ ! -f "$model" ]]; then
		model="$(ollama show --modelfile "$model" | awk '$1 == "FROM" && !n++ {print $2}')"
	fi
	[[ -r "$model" ]] || {
		echo "error: cannot read the model file: $model" >&2
		exit 1
	}
	# --no-repack keeps the weights mapped from the file, so the system can reclaim them.
	systemd-run --user --quiet --collect --unit="$unit" --property=Nice=5 -- \
		"$server" --host 127.0.0.1 --port "$port" --no-ui \
		--model "$model" --alias adi-code \
		--device none --gpu-layers 0 --fit off --no-repack \
		--threads "${ADI_THREADS:-6}" --ctx-size "${ADI_CTX:-16384}" --parallel 1 \
		--flash-attn on --cache-ram 1024 --temp 0 \
		--jinja --chat-template-file "$root/llama.cpp/models/templates/Qwen3-Coder.jinja"
	echo "loading $model ..."
	for _ in $(seq 180); do
		if answers; then
			echo "ADI answers at http://127.0.0.1:$port/v1 as adi-code"
			exit 0
		fi
		running || {
			echo "error: it stopped while loading:" >&2
			journalctl --user -u "$unit" -n 15 --no-pager -o cat >&2
			exit 1
		}
		sleep 1
	done
	echo "error: not ready after 3 minutes; see: $0 log" >&2
	exit 1
	;;
stop)
	if running; then
		systemctl --user stop "$unit"
		echo "ADI stopped"
	else
		echo "ADI is not running"
	fi
	;;
status)
	if answers; then
		echo "ADI answers at http://127.0.0.1:$port/v1"
		pid="$(systemctl --user show -p MainPID --value "$unit")"
		awk '/^RssAnon/ {printf "  own memory: %.1f GB\n", $2 / 1048576}
			/^RssFile/ {printf "  model pages in memory, reclaimable: %.1f GB\n", $2 / 1048576}' \
			"/proc/$pid/status"
	elif running; then
		echo "ADI is loading"
	else
		echo "ADI is not running"
	fi
	;;
log) journalctl --user -u "$unit" -n "${2:-40}" --no-pager -o cat ;;
*)
	sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
	exit 2
	;;
esac
