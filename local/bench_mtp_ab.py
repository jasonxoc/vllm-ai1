"""Decode t/s + MTP acceptance for one engine: c1-2k-512 (3 prompts) x N repeats, plus c=2."""
import json, sys, time, re, statistics, threading, urllib.request
port, label, reps = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2
base = f"http://127.0.0.1:{port}"
wl = json.load(open("/home/jason/src/vllm/optimize-models/runs/wl/c1-2k-512.json"))
model = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]

def metrics():
    text = urllib.request.urlopen(base + "/metrics").read().decode()
    out = {}
    for k in ("vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_draft_tokens_total",
              "vllm:spec_decode_num_accepted_tokens_total"):
        out[k.split("spec_decode_")[1]] = sum(float(m) for m in re.findall(rf"^{k}{{[^}}]*}} (\S+)", text, re.M))
    return out

def run(req, results):
    body = json.dumps(dict(model=model, prompt=req["prompt"], max_tokens=req["output_tokens"], temperature=0,
                           ignore_eos=True, stream=True, stream_options={"include_usage": True})).encode()
    r = urllib.request.Request(base + "/v1/completions", body, {"Content-Type": "application/json"})
    t0 = time.monotonic(); first = None; n = 0
    with urllib.request.urlopen(r, timeout=600) as resp:
        for line in resp:
            if not line.startswith(b"data: {"):
                continue
            d = json.loads(line[6:])
            if d.get("choices") and d["choices"][0].get("text"):
                first = first or time.monotonic()
            if d.get("usage"):
                n = d["usage"]["completion_tokens"]
    t1 = time.monotonic()
    results.append(dict(label=req["label"], ttft=first - t0, tps=(n - 1) / (t1 - first), n=n))

def phase(reqs, conc):
    m0 = metrics(); res = []
    for i in range(0, len(reqs), conc):
        ts = [threading.Thread(target=run, args=(q, res)) for q in reqs[i:i + conc]]
        [t.start() for t in ts]; [t.join() for t in ts]
    m1 = metrics()
    d = {k: m1[k] - m0[k] for k in m0}
    acc = d["num_accepted_tokens_total"] / d["num_draft_tokens_total"] if d["num_draft_tokens_total"] else 0
    mal = 1 + d["num_accepted_tokens_total"] / d["num_drafts_total"] if d["num_drafts_total"] else 0
    return res, acc, mal

run(dict(wl[0], output_tokens=16), [])   # warmup
for conc in (1, 2):
    reqs = [q for _ in range(reps) for q in wl]
    res, acc, mal = phase(reqs, conc)
    tps = [r["tps"] for r in res]
    print(f"{label} c={conc}: decode t/s/req median {statistics.median(tps):.1f} mean {statistics.mean(tps):.1f} "
          f"[{min(tps):.0f}-{max(tps):.0f}] n={len(tps)} | accept {acc:.1%} mean-accept-len {mal:.2f}")
    for lab in dict.fromkeys(r["label"] for r in res):
        print(f"    {lab:40s} " + " ".join(f"{r['tps']:.0f}" for r in res if r["label"] == lab))
