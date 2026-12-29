#!/usr/bin/env bash
# ADI's models and the router in front of them (adi/router.py).
#
#   adi-models.sh install     write the three user services and start them
#   adi-models.sh xbox        start the worker on the Xbox, and the model that runs there
#   adi-models.sh status      what is running, and the last requests
#   adi-models.sh test        four requests like Ari's, with speed and load on this PC
#   adi-models.sh stop        stop everything (`install` starts it again)
#   adi-models.sh uninstall   stop everything and remove the services
#
# adi-quick   every request. Qwen3-Coder 30B in 3 bits, 13 of 48 layers on the Xbox and 10 GB here,
#             never more than 14; or, installed with ADI_MODEL=7b, qwen2.5-coder:7b with 24 of
#             28 layers on the Xbox, which is faster and leaves this PC freer but codes worse
# adi-code    off unless installed with ADI_CODE_ON=pc: then qwen3-coder:30b writes the code
#             here, 3 threads, lowest priority, on demand. It needs 19 GB and froze a 28 GB PC
# adi-router  http://127.0.0.1:11436, the address programs use in place of Ollama's
#
# After the console restarts, run `xbox` again: it needs XBOX_IP, XBOX_USER and XBOX_PASS,
# and asks for those that are not set. The password is not saved. Model files stay in
# Ollama, which is not changed. Everything listens on this PC only.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
server="$root/build-adi/bin/llama-server"
units="$HOME/.config/systemd/user"
all=(adi-router adi-quick adi-code)
big="$(dirname "$root")/models/Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf"
code=qwen3-coder:30b

fail() { echo "error: $*" >&2; exit 1; }
file_of() {
	local f
	f="$(ollama show --modelfile "$1" 2>/dev/null | awk '$1 == "FROM" && !n++ {print $2}')"
	[[ -r "$f" ]] || fail "cannot read $1; get it with: ollama pull $1"
	printf '%s' "$f"
}
answers() { curl -fsS -m 3 "http://127.0.0.1:$1" >/dev/null 2>&1; }
wait_for() { # port/path, unit, seconds
	local _
	for _ in $(seq "$3"); do
		answers "$1" && return 0
		sleep 1
	done
	echo "error: $2 is not ready after $3 s; its last messages:" >&2
	journalctl --user -u "$2" -n 8 --no-pager -o cat | cut -c1-200 >&2
	return 1
}
stop_all() { systemctl --user disable --now "${all[@]}" 2>/dev/null || true; }

case "${1:-}" in
install)
	[[ -x "$server" ]] || fail "build llama-server first (see adi/README.md)"
	code_on="${ADI_CODE_ON:-xbox}"
	[[ "$code_on" == xbox || "$code_on" == pc ]] || fail "ADI_CODE_ON is xbox or pc"
	case "${ADI_MODEL:-30b}" in
	30b)
		[[ -r "$big" ]] || fail "the 3-bit model is missing: $big"
		quick_file="$big" title="Qwen3-Coder 30B, 3 bits"
		;;
	7b) quick_file="$(file_of qwen2.5-coder:7b)" title="Qwen2.5-Coder 7B" ;;
	*) fail "ADI_MODEL is 30b or 7b" ;;
	esac
	code_file="$(file_of "$code")"
	if [[ -z "${XBOX_IP:-}" ]]; then
		read -r -p "Xbox IP [192.168.1.245]: " XBOX_IP </dev/tty
		XBOX_IP="${XBOX_IP:-192.168.1.245}"
	fi
	[[ "$XBOX_IP" =~ ^[0-9.]+$ ]] || fail "not an address: $XBOX_IP"
	"$root/adi/adi-service.sh" stop
	mkdir -p "$units"
	worker="$XBOX_IP:50052"
	if [[ "$quick_file" == "$big" ]]; then
		rules="$(python3 -I "$root/adi/place-layers.py" "$big" 13 "$worker")" || fail "cannot read $big"
		# Four conversations share the memory, so Ari's long instructions are not read
		# again for every question.
		options="--gpu-layers 14 --override-tensor \"${rules//\\/\\\\}\" --threads 4 --parallel 4 --kv-unified --chat-template-file \"$root/llama.cpp/models/templates/Qwen3-Coder.jinja\""
		limits=$'Nice=19\nCPUSchedulingPolicy=idle\nIOSchedulingClass=idle\nMemoryHigh=13G\nMemoryMax=14G\nMemorySwapMax=0'
	else
		options="--gpu-layers 25 --override-tensor \"^blk\\\\.([4-9]|1[0-9]|2[0-7])\\\\.=RPC0[$worker],^(output|output_norm|token_embd)\\\\.=CPU\" --threads 4 --poll 0 --parallel 1"
		limits=$'Nice=10\nCPUQuota=400%'
	fi
	cat >"$units/adi-quick.service" <<E
[Unit]
Description=ADI: $title, shared with the Xbox
StartLimitIntervalSec=0

[Service]
ExecStart="$server" --host 127.0.0.1 --port 11501 --no-ui --model "$quick_file" --alias adi-quick --rpc $worker --device RPC1 $options --fit off --no-repack --ctx-size 8192 --batch-size 512 --ubatch-size 512 --flash-attn on --cache-ram 0 --ctx-checkpoints 0 --temp 0 --jinja
$limits
Restart=always
RestartSec=60

[Install]
WantedBy=default.target
E
	cat >"$units/adi-code.service" <<E
[Unit]
Description=ADI: writing code, on this PC at the lowest priority

[Service]
ExecStart="$server" --host 127.0.0.1 --port 11500 --no-ui --model "$code_file" --alias adi-code --device none --gpu-layers 0 --fit off --no-repack --threads 3 --threads-batch 6 --ctx-size 16384 --parallel 1 --flash-attn on --cache-ram 1024 --temp 0 --sleep-idle-seconds 3600 --jinja --chat-template-file "$root/llama.cpp/models/templates/Qwen3-Coder.jinja"
Nice=19
CPUSchedulingPolicy=idle
IOSchedulingClass=idle
MemorySwapMax=0
Restart=on-failure
RestartSec=10
E
	cat >"$units/adi-router.service" <<E
[Unit]
Description=ADI: sends each request to the model for its job

[Service]
Environment=ADI_CODE_ON=$code_on
ExecStart=/usr/bin/python3 -u "$root/adi/router.py"
Restart=always
RestartSec=5

[Install]
WantedBy=default.target
E
	systemctl --user daemon-reload
	systemctl --user enable adi-quick adi-router 2>/dev/null
	systemctl --user stop adi-code # it starts again when it is needed
	systemctl --user restart adi-router
	wait_for 11436/adi/health adi-router 20
	echo "model: $title"
	[[ "$code_on" == xbox ]] || echo "code is written by the 4-bit 30B on this PC"
	echo "installed; the router answers at http://127.0.0.1:11436"
	echo "next: $0 xbox"
	;;
xbox)
	[[ -e "$units/adi-quick.service" ]] || fail "run $0 install first"
	[[ -n "${XBOX_IP:-}" ]] || XBOX_IP="$(sed -n 's/.*--rpc \([0-9.]*\):.*/\1/p' "$units/adi-quick.service")"
	[[ -n "${XBOX_USER:-}" ]] || read -r -p "Device Portal user: " XBOX_USER </dev/tty
	if [[ -z "${XBOX_PASS:-}" ]]; then
		read -r -s -p "Device Portal password (not shown or saved): " XBOX_PASS </dev/tty
		echo
	fi
	export XBOX_IP XBOX_USER XBOX_PASS
	systemctl --user stop adi-quick
	"$root/adi/adi-worker.sh" start
	systemctl --user start adi-quick
	echo "loading the model ..."
	wait_for 11501/health adi-quick 420
	echo "ready"
	;;
status)
	for u in "${all[@]}"; do printf '%-11s %s\n' "$u" "$(systemctl --user is-active "$u" || true)"; done
	answers 11501/health && echo "the Xbox model answers" || echo "the Xbox model does not answer"
	journalctl --user -u adi-router -n 12 --no-pager -o cat
	;;
test)
	answers 11436/adi/health || fail "the router is not running; run $0 install"
	python3 -I - "$root" <<'P'
import json, os, subprocess, threading, time, urllib.request
late, busy = [], threading.Event()
def probe():
    while not busy.is_set():
        t = time.perf_counter(); time.sleep(0.02)
        late.append((time.perf_counter() - t) * 1000)
def cpu():
    total = 0
    for u in ("adi-quick", "adi-code", "adi-router"):
        v = subprocess.run(["systemctl", "--user", "show", "-p", "CPUUsageNSec", "--value", u], capture_output=True, text=True).stdout.strip()
        total += int(v) if v.isdigit() else 0
    return total / 1e9
def log():
    out = subprocess.run(["journalctl", "--user", "-u", "adi-router", "-n", "1", "--no-pager", "-o", "cat"], capture_output=True, text=True).stdout
    return out.split(":")[0].strip()
threading.Thread(target=probe, daemon=True).start()
for model, q in (("qwen3:8b", "¿Qué comando de Ubuntu ordena los programas por memoria usada?"),
                 ("llama3.1:8b", "Explica en dos frases qué es una dirección IP."),
                 ("deepseek-coder-v2:16b-ctx8k", "Escribe una función en Python que quite duplicados de una lista sin cambiar el orden."),
                 ("deepseek-coder-v2:16b-ctx8k", "Escribe una función en Python que cuente las palabras de un archivo.")):
    late.clear(); c, t = cpu(), time.time()
    body = {"model": model, "messages": [{"role": "user", "content": q}], "stream": False, "options": {"num_predict": 250, "temperature": 0}}
    r = urllib.request.Request("http://127.0.0.1:11436/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        a = json.load(urllib.request.urlopen(r, timeout=600))
    except Exception as e:
        print(f"{model}: FAILED {e}"); continue
    wall = time.time() - t; time.sleep(0.5); slow = sorted(late)
    print(f"##### Ari asks for {model} -> {log()}: {wall:.1f} s, {1e9 * a['eval_count'] / max(a['eval_duration'], 1):.1f} tok/s, "
          f"{(cpu() - c) / wall:.1f} of {os.cpu_count()} threads busy, worst delay {slow[int(len(slow) * .99)] - 20:.0f} ms")
    print(a["message"]["content"], "\n")
P
	;;
stop) stop_all; echo "stopped" ;;
uninstall)
	stop_all
	rm -f "$units"/adi-{router,quick,code}.service
	systemctl --user daemon-reload
	echo "removed"
	;;
*)
	sed -n '2,23p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
	exit 2
	;;
esac
