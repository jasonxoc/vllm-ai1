# 23 · Benchmarks — how this build's numbers were earned

[← index](README.md) · prev: [22 · Chat templates](22-chat-templates.md) · next: [patches/](patches/README.md)

Every architectural decision in this repo is justified by measurement, and
the measurements live in three places. This chapter is the guide to reading
them — and to the *methodology*, which is the more transferable part.

| Source | Scope |
|---|---|
| [`recipe/BENCHMARKS.md`](../recipe/BENCHMARKS.md) | the PP=2 production build: engine start, batch tokens, stage split, KV quant |
| [`iiusi0n/docs/RESULTS.md`](../iiusi0n/docs/RESULTS.md) (+ [PERFORMANCE.md](../iiusi0n/docs/PERFORMANCE.md), [GUIDE.md](../iiusi0n/docs/GUIDE.md)) | the 1×GPU SSD-offload build: generation/prefill sweeps, AIO depth, row cache |
| [`optimize-models/`](../optimize-models/README.md) | a reusable benchmarking *skill*: hardware probes, candidate grids, saved runs (E001…E005) |

---

## 1. The methodology (steal this)

From [recipe/BENCHMARKS.md — Method](../recipe/BENCHMARKS.md), verbatim
principles:

1. **≥2 repeats, usually 4.** Decode on this host moves 10–20% run-to-run; a
   single measurement "proves nothing".
2. **Discard the first request after start** — Triton/JIT spikes poison
   point one.
3. **Anti-cache salt**: benchmarks inject unique tokens so repeated prompts
   don't hit the [prefix cache](11-kv-cache-and-caching.md#2-prefix-caching)
   (measuring a cache hit as if it were compute is the classic LLM-bench sin).
4. **Measure the thing you mean**: engine start = launch → first HTTP 200 on
   `/health` (the *slowest* PP rank — stage imbalance is pure added time);
   disk I/O from `/proc/diskstats` samples, not from log lines that count
   files instead of tensors.
5. **Diagnose before blaming**: one 760 s start episode turned out to be the
   carrier drive at 84.7% util (`iostat`/`sar -d`), not the build — recorded
   as a caveat *in the benchmark file*.
6. **Pinned artifacts**: [iiusi0n/results/manifest.json](../iiusi0n/results/)
   pins inputs; temperature zero, thinking disabled, EOS ignored for
   generation sweeps.

```mermaid
flowchart LR
    cfg["freeze config<br/>(env file, model rev, flags)"] --> warm["start engine,<br/>discard warmup request"]
    warm --> run["N≥2 repeats,<br/>anti-cache salted prompts"]
    run --> collect["tokens/s, TTFT, ITL p50/p99,<br/>KV tok capacity, start time"]
    collect --> compare["paired comparison vs baseline,<br/>same day, same drive state"]
```

## 2. Headline numbers (what they bought)

From the two benchmark docs, the decisions and their evidence:

- **PLE off the mmap path → instant loader**: engine start 680 s → **150–166 s**,
  page-cache peak 22.5 GiB → 5.35 GiB, swap 66–69% → 2–3%
  (recipe: "Engine start" table; the loader work is
  [p0005](patches/0005-ple-ssd-offload.md) + recipe patches 05/06).
- **PP weight filter ([p0003](patches/0003-skip-other-pp-stage-weights.md))**:
  disk bytes during start 124 GiB → 96 GiB (each rank reads only its slab).
- **`MAX_BATCH_TOKENS=4096` beats 2048 and 8192** on every axis measured —
  including over vLLM's own "should be 2048 under spec decode" hint
  (recipe: "Batch tokens" table; interacts with
  [p0012](patches/0012-spec-pad-mamba-splits-mixed-prefill.md)).
- **INT8 KV cache ([p0007](patches/0007-int8-fp8-kv-cache-qsa.md))**:
  KV capacity 744 k tokens (BF16) → **1.35 M tokens** at 0.90 GPU-memory
  fraction — the difference between 2.8× and 5.2× the 262 k context in flight.
- **Single-GPU SSD-offload build** ([iiusi0n/results](../iiusi0n/docs/RESULTS.md)):
  103 tok/s single-user decode, 667 tok/s aggregate @16 concurrent, 2.6 k
  tok/s prefill @8 k — on a 180 W-capped card with SATA SSD storage. These
  are the numbers that prove "95 GiB table on SSD" is not a last resort but a
  working design.
- **Asgard template** ([22](22-chat-templates.md)): +1.4 BFCL points paired,
  −5.2 for `xhigh` effort — quality measured the same way as speed.

## 3. The optimization skill (`optimize-models/`)

[`optimize-models/`](../optimize-models/README.md) packages the methodology
as an agent skill ([SKILL.md](../optimize-models/SKILL.md)): a Rust
**quickbench** orchestrator (hardware probe → candidate grid → job runs →
report), 16 evidence rows from third-party CMP 170HX reports, 25 indexed
sources, and saved experiment runs
([`runs/E001…E005`](../optimize-models/runs/)). Its honest disclaimer is
part of the method: third-party numbers are labeled as such; local claims
require local runs with pinned configs. Use it when bringing a *new* model to
this hardware:

```bash
cargo build --release --manifest-path optimize-models/quickbench/Cargo.toml
QB=optimize-models/quickbench/target/release/cmp-quickbench
$QB plan > candidate-grid.json
$QB run <job.json> ./runs/E00N
$QB report ./runs/E00N
```

## 4. Metrics glossary

| Metric | Meaning | Where it's exposed |
|---|---|---|
| **TTFT** | time to first token (prefill + queue) | benchmark harnesses; vLLM logs |
| **ITL / TPOT** | inter-token latency / time per output token (decode speed) | harnesses |
| **Aggregate tok/s** | all requests' output tokens per second | harnesses |
| **KV cache tokens** | how many tokens of KV the pool holds (`gpu_memory_utilization` × free VRAM ÷ bytes/token) | engine boot log; `/metrics` |
| **Prefix hit rate** | fraction of prompt tokens served from cache | `/metrics`, `prompt_tokens_details.cached_tokens` |
| **Spec acceptance** | fraction of draft tokens accepted | [`vllm/v1/spec_decode/metrics.py`](../src/vllm/v1/spec_decode/metrics.py) |
| **Engine start** | launch → first `/health` 200 | recipe methodology |

## 5. Reproducing any number

1. Rebuild per [../README.md#rebuild](../README.md#rebuild) (BASE + patches +
   pinned venv).
2. Start with the recipe profile:
   [`recipe/serve/awq-pp2.env`](../recipe/serve/awq-pp2.env) via
   [`serve.sh`](../recipe/serve/serve.sh) (single-GPU: the
   [iiusi0n guide](../iiusi0n/docs/GUIDE.md)).
3. Wait for `/health`; discard one request; run the harness with the salt;
   repeat ≥2.
4. Compare against the table *of the same day* — drive state and thermals
   drift; the recipe doc's caveat log exists because of exactly this.

### Web references

- [vLLM benchmarks README (upstream)](https://github.com/vllm-project/vllm/tree/main/benchmarks) — `benchmark_serving`, `benchmark_latency` — the harnesses these docs build on.
- [vLLM benchmarks README (harness usage)](https://github.com/vllm-project/vllm/blob/main/benchmarks/README.md).
- [iostat / sar — diagnosing drive-bound starts](https://www.man7.org/linux/man-pages/man1/iostat.1.html).
- [/proc/diskstats documentation](https://www.kernel.org/doc/Documentation/ABI/testing/procfs-diskstats).
