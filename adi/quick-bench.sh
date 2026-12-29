#!/usr/bin/env bash
# Compares settings for the model that answers quick questions on the Xbox: speed with a
# text as long as Ari's, load on this PC, and Ari's real answers with a 7B and a 3B.
# Puts adi-quick back as it was when it ends.
set -uo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
unit=adi-quick-bench
file="$HOME/.config/systemd/user/adi-quick.service"
[[ -e "$file" ]] || { echo "error: run adi/adi-models.sh install first" >&2; exit 1; }
[[ -n "${XBOX_IP:-}" ]] || XBOX_IP="$(sed -n 's/.*--rpc \([0-9.]*\):.*/\1/p' "$file")"
[[ -n "${XBOX_USER:-}" ]] || read -r -p "Device Portal user: " XBOX_USER </dev/tty
if [[ -z "${XBOX_PASS:-}" ]]; then
	read -r -s -p "Device Portal password (not shown or saved): " XBOX_PASS </dev/tty
	echo
fi
export XBOX_IP XBOX_USER XBOX_PASS
tmp="$(mktemp -d)"
back() {
	trap - EXIT
	systemctl --user stop "$unit" 2>/dev/null
	rm -rf "$tmp"
	echo "putting adi-quick back ..."
	"$root/adi/adi-models.sh" xbox 2>&1 | tail -n 1
}
trap back EXIT
trap 'exit 130' INT TERM
model_of() { ollama show --modelfile "$1" | awk '$1 == "FROM" && !n++ {print $2}'; }

cat >"$tmp/ask.py" <<'P'
import json, os, subprocess, sys, time, urllib.request
notes = "\n".join(f"- El equipo {i} de la red tiene {i % 7 + 2} discos, usa Ubuntu y se reinicia cada {i % 5 + 1} días." for i in range(1, 56))
body = {"messages": [{"role": "user", "content": notes + "\n\nExplica con detalle cómo organizar el mantenimiento de estos equipos."}],
        "max_tokens": 200, "temperature": 0}
def cpu():
    r = subprocess.run(["systemctl", "--user", "show", "-p", "CPUUsageNSec", "--value", sys.argv[1]], capture_output=True, text=True)
    return int(r.stdout) / 1e9
c, t = cpu(), time.time()
r = urllib.request.Request("http://127.0.0.1:11501/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
a = json.load(urllib.request.urlopen(r, timeout=400))["timings"]
w = time.time() - t
print(f"read {a['prompt_n']} at {a['prompt_per_second']:.0f} tok/s, wrote {a['predicted_n']} at {a['predicted_per_second']:.1f} tok/s, "
      f"{w:.0f} s in all, {(cpu() - c) / w:.1f} of {os.cpu_count()} threads")
P

try() { # label, model, layers on the console, their pattern, threads, polling, ask Ari too
	systemctl --user stop "$unit" 2>/dev/null
	"$root/adi/adi-worker.sh" start >"$tmp/worker" 2>&1 || { echo "$1: the worker did not start"; tail -n 2 "$tmp/worker"; return; }
	systemd-run --user --quiet --collect --unit="$unit" --property=Nice=10 --property=CPUQuota=400% -- \
		"$root/build-adi/bin/llama-server" --host 127.0.0.1 --port 11501 --no-ui --model "$(model_of "$2")" --alias adi-quick \
		--rpc "$XBOX_IP:50052" --device RPC1 --gpu-layers $(($3 + 1)) --fit off --no-repack \
		--override-tensor "^blk\\.$4\\.=RPC0[$XBOX_IP:50052],^(output|output_norm|token_embd)\\.=CPU" \
		--threads "$5" --poll "$6" --ctx-size 4096 --batch-size 512 --ubatch-size 512 --parallel 1 --flash-attn on \
		--cache-ram 0 --ctx-checkpoints 0 --temp 0 --jinja
	for _ in $(seq 240); do
		curl -fs -m 2 http://127.0.0.1:11501/health >/dev/null && break
		sleep 1
	done
	echo "$1: $(python3 -I "$tmp/ask.py" "$unit" 2>&1 | tail -n 1)"
	[[ "$7" == no ]] || "$root/adi/ari-check.sh" "¿Cómo veo qué programa usa más memoria en Ubuntu?" \
		"Mi disco está lleno, ¿cómo encuentro las carpetas más grandes?" | grep -v '^\[hybrid\]'
}

systemctl --user stop adi-quick
seven='([2-9]|1[0-9]|2[0-7])'
try "7B, 2 threads" qwen2.5-coder:7b 26 "$seven" 2 50 no
try "7B, 4 threads, no polling (today)" qwen2.5-coder:7b 26 "$seven" 4 0 no
try "7B, 4 threads" qwen2.5-coder:7b 26 "$seven" 4 50 yes
try "3B, 4 threads" qwen2.5:3b 36 '[0-9]+' 4 50 yes
