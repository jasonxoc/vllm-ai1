#!/usr/bin/env python3
"""Freeze exact-length prompts as token-ID arrays rendered with the official Qwen4
chat encoding (reasoning_effort=high, the provider default).
usage: make_workload.py OUT.json PROMPT_TOKENS OUTPUT_TOKENS COUNT OFFSET
Each prompt gets a distinct source document (no shared prefix beyond the template).
DISTINCT_FILL=1 pads short documents with the following files instead of repeating them."""
import json, sys, glob, os
from transformers import AutoTokenizer

out, P, O, COUNT, OFFSET = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
tok = AutoTokenizer.from_pretrained("/models/qwen4-35b-a3b-fp8", trust_remote_code=True)

SRC = os.path.expanduser("~/src/vllm/src/vllm")
DOCS = os.path.expanduser("~/src")
code = sorted(f for f in glob.glob(f"{SRC}/**/*.py", recursive=True) if os.path.getsize(f) > 60000)
prose = sorted(f for f in glob.glob(f"{DOCS}/*/*.md") + glob.glob(f"{DOCS}/*/docs/*.md") + glob.glob(f"{DOCS}/*/doc/*.md")
               if os.path.getsize(f) > 30000)
cats = [
    ("code", code, "Review the following Python module. Explain what it does, then rewrite its most complex function to be clearer.\n\n```python\n{}\n```"),
    ("prose", prose, "Summarize the following document for a new engineer, then list its open questions.\n\n{}"),
    ("reasoning", code[::-1], "Carefully reason step by step: identify every possible bug, race condition or edge case in this code and rank them by severity.\n\n```python\n{}\n```"),
]

def render(content):
    r = tok.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                tokenize=True, return_dict=True, reasoning_effort="high", preserve_thinking=True)
    ids = r["input_ids"] if isinstance(r, dict) or hasattr(r, "keys") else r
    ids = list(ids)
    return list(ids[0]) if ids and isinstance(ids[0], (list, tuple)) else ids

marker = "░MARK░"
reqs = []
for i in range(COUNT):
    label, files, tmpl = cats[i % 3]
    f = files[(OFFSET + i // 3) % len(files)]
    text = open(f, errors="replace").read()
    head, tail = tmpl.split("{}")
    body = tok.encode(text, add_special_tokens=False)
    if os.environ.get("DISTINCT_FILL") == "1":  # long contexts: pad with the following files, not repeats
        j = 1
        while len(body) < P:
            nxt = files[(OFFSET + i // 3 + j) % len(files)]
            body += tok.encode(f"\n\n# ---- {os.path.basename(nxt)} ----\n" + open(nxt, errors="replace").read(), add_special_tokens=False)
            j += 1
    while len(body) < P:
        body = body + body
    k = P - len(render(head + tail))
    for _ in range(50):
        ids = render(head + tok.decode(body[:k]) + tail)
        if len(ids) == P:
            break
        k += P - len(ids) if abs(P - len(ids)) > 1 else (1 if len(ids) < P else -1)
    else:
        raise SystemExit(f"could not hit exact length for {f}")
    reqs.append({"label": f"{label}-{P // 1024}k-{os.path.basename(f)}", "prompt": ids, "prompt_tokens": P, "output_tokens": O})
json.dump(reqs, open(out, "w"))
print(out, [r["label"] for r in reqs])
