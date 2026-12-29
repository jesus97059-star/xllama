#!/usr/bin/env python3
"""ADI's router: Ollama's API in front, one model per kind of job behind.

  quick questions   small model on the Xbox           (ADI_QUICK, port 11501)
  writing code      the same model; or, with ADI_CODE_ON=pc, the 30B on this PC
                    at the lowest priority           (ADI_CODE, port 11500)
  anything else     Ollama, untouched                 (ADI_OLLAMA, port 11435)

The name of the model in the request chooses the job, so programs keep asking for the
models they know. This PC runs a model only with ADI_CODE_ON=pc: then the 30B is started
when it is first needed, and also answers when the Xbox cannot. Otherwise the program gets
an error, because the 30B takes the memory the desktop needs and freezes it. While a streamed answer has not
begun, an empty piece goes out every few seconds so the program keeps waiting. Listens on this PC only, sends
nothing to the internet, and logs sizes and speeds, never the texts.
"""
import http.client
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("ADI_ROUTER_PORT", "11436"))
QUICK = int(os.environ.get("ADI_QUICK", "11501"))
CODE = int(os.environ.get("ADI_CODE", "11500"))
OLLAMA = int(os.environ.get("ADI_OLLAMA", "11435"))
PC_MODEL = os.environ.get("ADI_CODE_ON", "xbox") == "pc"
UNITS = {QUICK: "adi-quick", CODE: "adi-code"}
BEAT = float(os.environ.get("ADI_BEAT", "8"))  # seconds between empty pieces
FIRST_WORD = {QUICK: 400, CODE: 400}  # seconds to wait for the first word
JOBS = [
    (re.compile(r"^(adi-code|qwen3-coder|qwen2\.5-coder|deepseek-coder|deepseek-r1)\b"), CODE),
    (re.compile(r"^(adi-quick|qwen3:|qwen2\.5:|llama3\.1|phi3\.5|mistral|atla/selene-mini)"), QUICK),
]
# Ari's instructions for everyday questions ask for sections, examples and tables. This makes
# the answer about half as long, and so as slow. ADI_BRIEF=no turns it off.
BRIEF = os.environ.get("ADI_BRIEF", "yes") != "no"
EVERYDAY = re.compile(r"^(qwen3:|llama3\.1|phi3\.5)")
BRIEF_RULE = ("Regla final, por encima de cualquier formato pedido antes: contesta en el idioma de la pregunta, "
              "directo y breve. Primero la respuesta, en 120 palabras o menos, sin secciones de diagnóstico ni de "
              "verificación. Agrega comandos solo si se piden o hacen falta. Extiéndete únicamente si el usuario "
              "pide detalle, una lista completa o una explicación paso a paso.")
SAME_OPTION = ("temperature", "top_p", "top_k", "min_p", "seed", "stop", "repeat_penalty",
               "presence_penalty", "frequency_penalty")
starting = threading.Lock()


class Unavailable(Exception):
    pass


def job_of(model):
    port = next((port for pattern, port in JOBS if pattern.match(model or "")), None)
    return QUICK if port == CODE and not PC_MODEL else port


def say(text):
    print(text, flush=True)


def start_unit(port, action="start"):
    subprocess.run(["systemctl", "--user", action, "--no-block", UNITS[port]], check=False)


def to_openai(body, generate):
    """Ollama's request in the form llama-server takes."""
    if generate:
        messages = [{"role": "system", "content": body["system"]}] if body.get("system") else []
        messages.append({"role": "user", "content": body.get("prompt", "")})
    else:
        messages, ids, n = [], [], 0
        for m in body.get("messages", []):
            new = {"role": m.get("role", "user"), "content": m.get("content") or ""}
            if m.get("tool_calls"):
                new["tool_calls"], ids = [], []
                for c in m["tool_calls"]:
                    f = c.get("function", {})
                    args = f.get("arguments", {})
                    n += 1
                    ids.append(f"call_{n}")
                    new["tool_calls"].append({"id": ids[-1], "type": "function", "function": {
                        "name": f.get("name", ""),
                        "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
            elif new["role"] == "tool":
                new["tool_call_id"] = ids.pop(0) if ids else "call_0"
            messages.append(new)
    for m in messages:  # a switch of Qwen3, which these models would read as text
        m["content"] = re.sub(r"\s*/(no_)?think\s*$", "", m["content"])
    options = body.get("options") or {}
    limit = options.get("num_predict")
    if (BRIEF and not generate and EVERYDAY.match(body.get("model", "")) and not body.get("format")
            and not body.get("tools") and isinstance(limit, int) and limit >= 300):  # not a yes-or-no step
        if messages and messages[0]["role"] == "system":
            messages[0]["content"] += "\n\n" + BRIEF_RULE
        else:
            messages.insert(0, {"role": "system", "content": BRIEF_RULE})
    new = {"messages": messages, "stream": True, "stream_options": {"include_usage": True}}
    new.update({k: options[k] for k in SAME_OPTION if options.get(k) is not None})
    if isinstance(options.get("num_predict"), int) and options["num_predict"] > 0:
        new["max_tokens"] = options["num_predict"]
    if body.get("tools"):
        new["tools"] = body["tools"]
    form = body.get("format")
    if form == "json":
        new["response_format"] = {"type": "json_object"}
    elif isinstance(form, dict):
        new["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": form}}
    return new


def open_backend(port, path, body):
    """Sends the request; returns the connection and its answer, or raises Unavailable."""
    data = json.dumps(body).encode()
    deadline = time.time() + 180
    while True:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=FIRST_WORD[port])
        try:
            conn.request("POST", path, data, {"Content-Type": "application/json"})
            reply = conn.getresponse()
        except TimeoutError:
            conn.close()
            say(f"{UNITS[port]}: no answer in {FIRST_WORD[port]} s, restarting it")
            start_unit(port, "restart")
            raise Unavailable(f"{UNITS[port]} does not answer")
        except OSError as e:
            conn.close()
            if port == QUICK or time.time() > deadline:
                raise Unavailable(f"{UNITS[port]} is not running ({type(e).__name__})")
            if starting.acquire(blocking=False):
                try:
                    say(f"{UNITS[port]}: starting it")
                    start_unit(port)
                    time.sleep(2)
                finally:
                    starting.release()
            time.sleep(1)
            continue
        if reply.status == 200:
            return conn, reply
        text = reply.read().decode(errors="replace")
        conn.close()
        if reply.status == 503 and port != QUICK and time.time() < deadline:
            time.sleep(1)  # still loading
            continue
        if port == QUICK and (reply.status in (500, 503) or "exceed" in text):
            raise Unavailable("too long for the Xbox" if "exceed" in text else "the Xbox model is not ready")
        raise ValueError(f"{reply.status} {text[:500]}")


def parts(reply):
    """The pieces of a streamed answer, as (text, tool call pieces, end reason, timings)."""
    for line in reply:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        d = json.loads(line[6:])
        if "error" in d:
            raise ValueError(json.dumps(d["error"])[:500])
        choice = (d.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        yield delta.get("content") or "", delta.get("tool_calls") or [], choice.get("finish_reason"), d.get("timings")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def do_GET(self):
        if self.path == "/adi/health":
            return self.send_json(200, {"ok": True})
        self.to_ollama(b"")

    do_HEAD = do_DELETE = lambda self: self.to_ollama(self.read_body())

    def read_body(self):
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def do_POST(self):
        raw = self.read_body()
        path = self.path.split("?")[0]
        if path not in ("/api/chat", "/api/generate", "/v1/chat/completions"):
            return self.to_ollama(raw)
        try:
            body = json.loads(raw)
            port = job_of(body.get("model"))
            has_image = body.get("images") or any(
                m.get("images") or isinstance(m.get("content"), list) for m in body.get("messages") or [])
        except (ValueError, AttributeError, TypeError):
            return self.to_ollama(raw)
        if port is None or has_image:
            return self.to_ollama(raw)
        began = time.time()
        say(f"{UNITS[port]}: asked for {body['model']}")
        try:
            if path == "/v1/chat/completions":
                self.openai(body, port)
            else:
                self.ollama(body, port, path == "/api/generate")
        except (BrokenPipeError, ConnectionResetError):
            say(f"{UNITS[port]}: the program that asked for {body['model']} left after {time.time() - began:.0f} s")
            self.close_connection = True
        except Unavailable as e:
            self.fail(503, str(e))
        except ValueError as e:
            self.fail(400, str(e))

    def fail(self, status, text):
        say(f"error {status}: {text[:200]}")
        if getattr(self, "begun", False):
            self.chunk(json.dumps({"error": text}).encode() + b"\n")
            self.end()
        else:
            self.send_json(status, {"error": text})

    def send_json(self, status, value):
        data = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def begin(self, status, kind):
        self.begun = True
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def chunk(self, data):
        if data:
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()

    def end(self):
        self.wfile.write(b"0\r\n\r\n")
        self.begun = False

    def pick(self, port, path, body):
        """Opens the model for the job; the 30B stands in for the Xbox."""
        try:
            return (port, *open_backend(port, path, body))
        except Unavailable as e:
            if port != QUICK or not PC_MODEL:
                raise
            say(f"adi-quick: {e}; the 30B answers")
            return (CODE, *open_backend(CODE, path, body))

    def pick_with_beats(self, port, path, body, beat):
        """The same, sending an empty piece now and then until the answer begins."""
        box, ready, left = {}, threading.Event(), threading.Event()

        def work():
            try:
                box["value"] = self.pick(port, path, body)
                if left.is_set():
                    box["value"][1].close()
            except Exception as e:  # raised again below, in the thread that answers
                box["error"] = e
            ready.set()

        threading.Thread(target=work, daemon=True).start()
        try:
            while not ready.wait(BEAT):
                self.chunk(beat())
        except OSError:
            left.set()
            if "value" in box:
                box["value"][1].close()
            raise
        if "error" in box:
            raise box["error"]
        return box["value"]

    def ollama(self, body, port, generate):
        name, now = body["model"], lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        empty = not body.get("prompt") if generate else not body.get("messages")
        if empty:  # Ollama's way to load or unload a model; these manage themselves
            reason = "unload" if str(body.get("keep_alive")) in ("0", "0s") else "load"
            text = {"response": ""} if generate else {"message": {"role": "assistant", "content": ""}}
            return self.send_json(200, {"model": name, "created_at": now(), **text, "done": True, "done_reason": reason})

        def message(text, calls=None):
            if generate:
                return {"response": text}
            m = {"role": "assistant", "content": text}
            if calls:
                m["tool_calls"] = calls
            return {"message": m}

        start, stream = time.time(), body.get("stream", True)
        request = to_openai(body, generate)
        if stream:
            self.begin(200, "application/x-ndjson")
            beat = lambda: json.dumps({"model": name, "created_at": now(), **message(""), "done": False}).encode() + b"\n"
            used, conn, reply = self.pick_with_beats(port, "/v1/chat/completions", request, beat)
        else:
            used, conn, reply = self.pick(port, "/v1/chat/completions", request)
        try:
            texts, calls, reason, times = [], {}, "stop", {}
            for text, pieces, end, t in parts(reply):
                for p in pieces:
                    c = calls.setdefault(p.get("index", 0), {"name": "", "arguments": ""})
                    f = p.get("function") or {}
                    c["name"] += f.get("name") or ""
                    c["arguments"] += f.get("arguments") or ""
                reason, times = end or reason, t or times
                if text and stream:
                    self.chunk(json.dumps({"model": name, "created_at": now(), **message(text), "done": False},
                                          ensure_ascii=False).encode() + b"\n")
                elif text:
                    texts.append(text)
        finally:
            conn.close()
        tools = []
        for c in calls.values():
            try:
                args = json.loads(c["arguments"] or "{}")
            except ValueError:
                args = {}
            tools.append({"function": {"name": c["name"], "arguments": args}})
        last = {"model": name, "created_at": now(), **message("".join(texts), tools), "done": True,
                "done_reason": "length" if reason == "length" else "stop",
                "total_duration": int((time.time() - start) * 1e9), "load_duration": 0,
                "prompt_eval_count": times.get("prompt_n", 0) + times.get("cache_n", 0),
                "prompt_eval_duration": int(times.get("prompt_ms", 0) * 1e6),
                "eval_count": times.get("predicted_n", 0),
                "eval_duration": int(times.get("predicted_ms", 0) * 1e6)}
        if stream:
            self.chunk(json.dumps(last, ensure_ascii=False).encode() + b"\n")
            self.end()
        else:
            self.send_json(200, last)
        say(f"{UNITS[used]}: answered {name}, read {last['prompt_eval_count']}, wrote {last['eval_count']} "
            f"at {times.get('predicted_per_second', 0):.1f} tok/s, {time.time() - start:.1f} s in all")

    def openai(self, body, port):
        used, conn, reply = self.pick(port, "/v1/chat/completions", body)
        try:
            self.copy(reply)
        finally:
            conn.close()
        say(f"{UNITS[used]}: answered {body.get('model')} (OpenAI form)")

    def copy(self, reply):
        self.begin(reply.status, reply.getheader("Content-Type") or "application/octet-stream")
        while data := reply.read1(65536):
            self.chunk(data)
        self.end()

    def to_ollama(self, raw):
        conn = http.client.HTTPConnection("127.0.0.1", OLLAMA, timeout=900)
        try:
            head = {k: v for k, v in self.headers.items() if k.lower() in ("content-type", "accept")}
            conn.request(self.command, self.path, raw or None, head)
            reply = conn.getresponse()
            if self.command == "HEAD" or reply.status in (204, 304):
                self.send_response(reply.status)
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self.copy(reply)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except OSError as e:
            self.fail(502, f"Ollama does not answer: {type(e).__name__}")
        finally:
            conn.close()


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):  # a program that hung up is no error
            super().handle_error(request, client_address)


if __name__ == "__main__":
    server = Server(("127.0.0.1", PORT), Handler)
    server.daemon_threads = True
    say(f"ADI's router listens on 127.0.0.1:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        sys.exit(0)
