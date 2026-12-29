#!/usr/bin/env bash
# Tries five settings of the model that adi-quick runs, with texts like Ari's, and prints
# reading and writing speed, load on this PC and time stuck waiting for memory. About 15
# minutes; Ari cannot answer meanwhile. Puts adi-quick back as it was when it ends.
set -uo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
file="$HOME/.config/systemd/user/adi-quick.service"
unit=adi-tune-bench
[[ -r "$file" ]] || { echo "error: run adi/adi-models.sh install first" >&2; exit 1; }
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

# The service's own command, one argument per line, with the changes of each try.
cat >"$tmp/command.py" <<'P'
import re, shlex, sys
line = re.search(r"^ExecStart=(.*)$", open(sys.argv[1]).read(), re.M)[1]
args = shlex.split(line)
for change in sys.argv[2:]:
    flag, value = change.split("=")
    if flag in args: args[args.index(flag) + 1] = value
    else: args += [flag, value]
print("\0".join(args), end="\0")
P
cat >"$tmp/ask.py" <<'P'
import json, os, subprocess, sys, threading, time, urllib.request
name, unit = sys.argv[1:]
def cpu(): return int(subprocess.run(["systemctl", "--user", "show", "-p", "CPUUsageNSec", "--value", unit], capture_output=True, text=True).stdout) / 1e9
def ask(system, user, n):
    b = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "max_tokens": n, "temperature": 0}
    r = urllib.request.Request("http://127.0.0.1:11501/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))["timings"]
stuck, stop = [0.0], threading.Event()
def watch():
    while not stop.wait(2):
        stuck.append(next(float(l.split("avg10=")[1].split()[0]) for l in open("/proc/pressure/memory") if l.startswith("full")))
threading.Thread(target=watch, daemon=True).start()
notes = "\n".join(f"- El equipo {i} usa Ubuntu, tiene {i % 7 + 2} discos y se reinicia cada {i % 5 + 1} días." for i in range(1, 60))
rules = "\n".join(f"def regla_{i}(x):  # aplica la regla {i} y devuelve el valor corregido\n    return x + {i}" for i in range(75))
ask("Contesta con una palabra.", "hola", 4)
c, t = cpu(), time.time()
a = ask("Eres un asistente de sistemas. Usa estas notas.\n" + notes, "Explica cómo organizar el mantenimiento de los equipos.", 120)
b = ask("Eres un programador. Usa estas reglas.\n" + rules, "Escribe una función que aplique todas las reglas en orden y explica cada línea.", 120)
load = (cpu() - c) / (time.time() - t); stop.set()
print(f"{name:<34} question: read {a['prompt_n']} at {a['prompt_per_second']:.0f}, write {a['predicted_per_second']:.1f} | "
      f"code: read {b['prompt_n']} at {b['prompt_per_second']:.0f}, write {b['predicted_per_second']:.1f} | {load:.1f} of {os.cpu_count()} threads, stuck {max(stuck):.0f}%")
P
try() { # label, idle|low, changes
	local label="$1" class="$2" args props=(--property=Nice=19 --property=IOSchedulingClass=idle --property=MemoryHigh=13G --property=MemoryMax=14G --property=MemorySwapMax=0)
	shift 2
	[[ "$class" == low ]] || props+=(--property=CPUSchedulingPolicy=idle)
	systemctl --user stop "$unit" 2>/dev/null
	"$root/adi/adi-worker.sh" start >"$tmp/worker" 2>&1 || { echo "$label: the worker did not start"; tail -n 2 "$tmp/worker"; return; }
	mapfile -d '' -t args < <(python3 -I "$tmp/command.py" "$file" "$@")
	systemd-run --user --quiet --collect --unit="$unit" "${props[@]}" -- "${args[@]}"
	for _ in $(seq 420); do
		curl -fs -m 2 http://127.0.0.1:11501/health >/dev/null && break
		sleep 1
	done
	python3 -I "$tmp/ask.py" "$label" "$unit" 2>&1 | tail -n 1
}
systemctl --user stop adi-quick
try "1. today" idle
try "2. other attention" idle --flash-attn=off
try "3. 6 threads" idle --threads=6
try "4. 6 threads, other attention" idle --threads=6 --flash-attn=off
try "5. 6 threads, low but not idle" low --threads=6
