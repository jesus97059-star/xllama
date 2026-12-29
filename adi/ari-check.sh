#!/usr/bin/env bash
# Asks Ari a quick question and a coding one through its web service, and shows each answer,
# the time it took, the models that worked on it and Ari's own errors.
#   ari-check.sh ["another question" ...]
set -uo pipefail
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
[[ $# -gt 0 ]] || set -- "¿Para qué sirve el comando free -h en Ubuntu?" "Escribe una función en Python que invierta las palabras de una frase"
for question in "$@"; do
	since="$(date '+%Y-%m-%d %H:%M:%S')"
	start="$(date +%s%N)"
	curl -sN -m 600 -G http://127.0.0.1:9300/chat/stream --data-urlencode "message=$question" \
		-d "conversation_id=prueba-adi-$start" -w '\n%{http_code} first byte %{time_starttransfer} s' >"$tmp/raw"
	echo "##### $question"
	echo "$((($(date +%s%N) - start) / 1000000000)) s, HTTP $(tail -n 1 "$tmp/raw")"
	sleep 1
	echo "--- models"
	journalctl --user -u adi-router --since "$since" --no-pager -o cat | cut -c1-160
	echo "--- Ari's messages"
	journalctl -u ari-core --since "$since" --no-pager -o cat |
		grep -viE 'key|token|secret|password|bearer|INFO:' | cut -c1-200 | head -25
	echo "--- answer as the page receives it"
	head -n -1 "$tmp/raw" | python3 -I -c '
import json, sys
out = []
for line in sys.stdin:
    if not line.startswith("data:"):
        continue
    d = line[5:].rstrip("\r\n").removeprefix(" ")
    try:
        d = json.loads(d)
    except ValueError:
        out.append(d.replace("\\n", "\n")); continue
    if isinstance(d, dict):
        v = next((d[k] for k in ("token", "text", "content", "delta", "chunk", "error") if isinstance(d.get(k), str)), None)
        out.append(v if v is not None else "\n" + json.dumps(d, ensure_ascii=False)[:300] + "\n")
    else:
        out.append(str(d))
print("".join(out)[:2500])'
	echo
done
