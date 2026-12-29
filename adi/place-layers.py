#!/usr/bin/env python3
"""place-layers.py MODEL.gguf LAYERS IP:PORT: llama-server's --override-tensor value that puts
the last LAYERS layers of a mixture-of-experts model on the worker.

The console's GPU takes the attention matrices whose format its code has run (Q4_0, Q4_K,
Q6_K) and the layer norms. The rest goes to memory that the console's processor reads."""
import re, struct, sys
f = open(sys.argv[1], "rb"); n, ep = int(sys.argv[2]), sys.argv[3]
def r(s): return struct.unpack("<" + s, f.read(struct.calcsize("<" + s)))[0]
F = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
def val(t):
    if t == 8: return f.read(r("Q"))
    if t == 9:
        e, c = r("I"), r("Q")
        if e == 8:
            for _ in range(c): f.seek(r("Q"), 1)
        else: f.seek(c * struct.calcsize("<" + F[e]), 1)
        return None
    return r(F[t])
assert f.read(4) == b"GGUF"; r("I"); tensors, kv = r("Q"), r("Q"); layers = 0
for _ in range(kv):
    k = f.read(r("Q")); v = val(r("I"))
    if k.endswith(b".block_count"): layers = v
gpu, cpu = [], 0
for _ in range(tensors):
    name = f.read(r("Q")).decode()
    for _ in range(r("I")): r("Q")
    kind = r("I"); r("Q")
    m = re.match(r"blk\.(\d+)\.(\w+)\.weight$", name)
    if m and int(m[1]) >= layers - n and re.match(r"attn_(q|k|v|output|norm)$|ffn_norm$", m[2]):
        if m[2].endswith("norm") or kind in (2, 12, 14): gpu.append(f"{m[1]}\\.{m[2]}")
        else: cpu += 1
rules = [f"^blk\\.({'|'.join(gpu)})\\.=RPC0[{ep}]"] if gpu else []
print(",".join(rules + ["^(output|output_norm|token_embd)\\.=CPU"]))
print(f"{len(gpu)} attention weights on the console's GPU, {cpu} on its processor", file=sys.stderr)
