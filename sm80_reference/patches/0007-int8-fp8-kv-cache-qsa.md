# Patch 0007 — INT8/FP8 per-token-head KV cache on the QSA path

[← patch registry](README.md) · [11 · KV cache](../11-kv-cache-and-caching.md)
Patch: [`0007-INT8-FP8-per-token-head-KV-cache-on-the-QSA-path.patch`](../../patches/0007-INT8-FP8-per-token-head-KV-cache-on-the-QSA-path.patch) (~465 lines)
Files: [`ops/qsa.py`](../../src/vllm/models/qwen4_exp/nvidia/ops/qsa.py), [`qsa.py`](../../src/vllm/models/qwen4_exp/nvidia/qsa.py), [`vllm/v1/worker/gpu/model_runner.py`](../../src/vllm/v1/worker/gpu/model_runner.py), [`vllm/v1/worker/utils.py`](../../src/vllm/v1/worker/utils.py).

## What

Accepts `int8_per_token_head` / `fp8_per_token_head` KV cache dtypes on the
[QSA sparse-attention](../12-attention-and-qsa.md) path:

- **fp32 scale caches** (per token, per head, K and V) allocated *outside* the
  KV pages;
- **store path** quantizes inside the core kernel;
- **`QUANT` branch** in the split-K sparse attention Triton kernel: widen
  int8/fp8 → BF16 (exact on sm_80), apply K-scale to scores, V-scale to
  probabilities;
- **bypasses** upstream's fused-prepare and fp8 decode kernels (different
  layouts);
- **scale caches follow copy-on-write block copies** (fix "K1") — a shared
  block's scales are cloned with its KV.

## Why

262 k context × GQA heads makes KV the dominant VRAM consumer after weights.
INT8 halves it; measured capacity 744 k → **1.35 M tokens** at
`gpu_memory_utilization=0.90` (recipe benchmarks). Per-token-head granularity
is what keeps accuracy: attention sinks and RoPE'd channels have per-position
outliers that per-tensor scales destroy.

## How (math)

$$k^q_{t,h} = \mathrm{round}(k_{t,h}/s_{t,h}),\quad \mathrm{score}_t = (q \cdot k^q_t)\, s^K_t,\quad o = \sum_t p_t\, v^q_t\, s^V_t$$

Scale-after-dot is exact because $s_{t,h}$ is constant across the head dim
for that token. Kernel: `_qsa_sparse_paged_gqa_splitk_kernel` gains
`stride_s_*` and `QUANT: tl.constexpr`.

## sm_80 relevance

Ampere has **no FP8 tensor cores**: FP8 here is purely a storage format
(widened exactly); INT8 is the recommended dtype because int8 conversion and
arithmetic are first-class sm_80. The patch's kernel comments walk the
per-architecture MMA options (sm_89/sm_120 fp8 mma; sm_90/100 wgmma; sm_80
none) — see [03](../03-sm80-ampere-ga100.md).

## Verification

Equivalence runs vs BF16 KV on the QSA test scaffolding; long-context quality
spot checks; CoW test (two requests sharing a prefix, one diverging — scales
must not cross-contaminate).

## References

- Chapter: [11 · KV cache §3](../11-kv-cache-and-caching.md) (with diagram).
- [KVQuant (arXiv:2401.18079)](https://arxiv.org/abs/2401.18079) — per-channel/per-token KV quant background.
