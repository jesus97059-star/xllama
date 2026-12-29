#!/usr/bin/env python3
"""Asks a model in the local Ollama every question in adi/exam/, like exam.sh does on ADI.

    exam-ollama.py MODEL [MODEL ...]
    exam-ollama.py --service        the same questions to ADI's service (adi-service.sh)

Answers appear as they are written and are saved in ../results/. Their code is never run.
Ollama's models and settings are not changed; each model leaves memory when it finishes.
"""
import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
SERVICE = "http://127.0.0.1:" + os.environ.get("ADI_PORT", "11500")
HOST = os.environ.get("ADI_OLLAMA_URL", "http://127.0.0.1:11434")
LIMIT = 1500


def call(path, body=None, host=HOST):
    data = None if body is None else json.dumps(body).encode()
    head = {"Content-Type": "application/json"}
    return urllib.request.urlopen(urllib.request.Request(host + path, data, head), timeout=900)


def ask_ollama(model, messages, say):
    """Streams one answer; returns (tokens, tokens per second, cut at the limit)."""
    options = {"temperature": 0, "num_ctx": 4096, "num_predict": LIMIT}
    last = {}
    with call("/api/chat", {"model": model, "messages": messages, "options": options}) as reply:
        for line in reply:
            last = json.loads(line)
            if "error" in last:
                sys.exit(f"\nOllama: {last['error']}")
            say(last.get("message", {}).get("content", ""))
    n = last.get("eval_count", 0)
    speed = n / max(last.get("eval_duration", 0) / 1e9, 1e-9)
    return n, speed, last.get("done_reason") == "length"


def ask_service(model, messages, say):
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": LIMIT, "stream": True}
    n, speed, cut = 0, 0.0, False
    with call("/v1/chat/completions", body, SERVICE) as reply:
        for line in reply:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            part = json.loads(line[6:])
            if "error" in part:
                sys.exit(f"\nADI: {part['error']}")
            for choice in part.get("choices", []):
                say(choice.get("delta", {}).get("content") or "")
                cut = cut or choice.get("finish_reason") == "length"
            if "timings" in part:
                n, speed = part["timings"]["predicted_n"], part["timings"]["predicted_per_second"]
    return n, speed, cut


def available_gb():
    text = pathlib.Path("/proc/meminfo").read_text()
    return int(re.search(r"MemAvailable:\s+(\d+)", text)[1]) * 1024 / 1e9


def exam(model, ask, label):
    safe = re.sub(r"[^\w.-]", "_", model)
    out = ROOT.parent / "results" / f"exam-{label}-{safe}-{time.strftime('%Y%m%d-%H%M%S')}.txt"
    with open(out, "w", encoding="utf-8") as f:

        def say(text):
            print(text, end="", flush=True)
            f.write(text)

        say(f"model {model}, {label}\n")
        for q in sorted((ROOT / "adi" / "exam").glob("*.txt")):
            question = q.read_text(encoding="utf-8").strip()
            say(f"\n##### {q.name}\n\n{question}\n\n----- answer\n\n")
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": question},
            ]
            n, speed, cut = ask(model, messages, say)
            say(f"\n\n----- {n} tokens, {speed:.1f} tok/s{', CUT at the token limit' if cut else ''}\n")
    print(f"\nsaved: {out}\n")


def main():
    if sys.argv[1:] == ["--service"]:
        try:
            call("/health", host=SERVICE).close()
        except (urllib.error.URLError, OSError) as e:
            sys.exit(f"ADI's service does not answer at {SERVICE}: {e}")
        exam("adi-code", ask_service, "service")
        return
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    try:
        with call("/api/tags") as reply:
            sizes = {m["name"]: m["size"] / 1e9 for m in json.load(reply)["models"]}
    except urllib.error.URLError as e:
        sys.exit(f"Ollama does not answer at {HOST}: {e.reason}")
    for model in sys.argv[1:]:
        if model not in sizes:
            sys.exit(f"{model} is not in Ollama. Installed: {', '.join(sorted(sizes))}")
    for model in sys.argv[1:]:
        free = available_gb()
        if free < sizes[model] + 2:
            print(f"SKIPPED {model}: needs about {sizes[model] + 2:.0f} GB, {free:.0f} GB available")
            continue
        exam(model, ask_ollama, "ollama")
        call("/api/generate", {"model": model, "keep_alive": 0}).read()


if __name__ == "__main__":
    main()
