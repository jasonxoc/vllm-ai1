# 12 · Attention & QSA — sparse attention on Ampere

[← index](README.md) · prev: [11 · KV cache & caching](11-kv-cache-and-caching.md) · next: [13 · Speculative decoding](13-speculative-decoding.md)

The Qwen4-Exp model's full-attention layers use **QSA** — a *sparse* attention
scheme where each query attends only to a learned, indexer-selected subset of
past tokens. This chapter covers: dense attention backends on sm_80 (what the
rest of vLLM uses), the QSA machinery (indexer → budget → block selection →
split-K kernel), and how patch
[p0007](patches/0007-int8-fp8-kv-cache-qsa.md) plugs quantized KV into it.
KV-cache *management* is covered in [11](11-kv-cache-and-caching.md).

---

## 1. Dense attention on sm_80 — the baseline

For ordinary full-attention models vLLM dispatches to a backend chosen at
boot (`--attention-backend` / auto): FlashAttention (2 for Ampere), FlashInfer,
Triton-native, etc. The selection lives in
[`vllm/platforms/cuda.py`](../src/vllm/platforms/cuda.py) and
[`vllm/v1/attention/`](../src/vllm/v1/attention/); the layer API every backend
implements is
[`AttentionLayerBase`](../src/vllm/model_executor/layers/attention_layer_base.py).

Key sm_80 facts for attention kernels:

- FlashAttention-2 supports Ampere (sm_80) fully — the FA2 paper targets A100.
- **FlashMLA / fp8-MMA paths do not**: sm_80 lacks FP8 tensor cores and the
  Hopper wgmma instructions; kernels degrade to upcast-then-compute (the QSA
  kernel comments spell this out per architecture: sm_89/sm_120 run FP8
  `mma.sync`, sm_90/sm_100 need wgmma with tiles too big here, **below sm_89
  dequantize K to fp16/bf16 first**).

> Deep dive: [FlashAttention-2 (arXiv:2307.08691)](https://arxiv.org/abs/2307.08691) ·
> [FlashAttention repo — supported hardware](https://github.com/Dao-AILab/flash-attention) ·
> [vLLM attention backends overview](https://docs.vllm.ai/en/latest/api/vllm/v1/attention/backends/).

## 2. Why sparse attention at all

At 262 k context, dense attention cost per token is $O(T)$ in *both* compute
and cache reads — for the QSA layers that dominates decode. QSA keeps a
full-attention KV cache but reads only a **budgeted subset** per query:

$$o_t = \sum_{j \in \mathcal{S}_t} \frac{\exp(q_t\cdot k_j/\sqrt{d})}{\sum_{j' \in \mathcal{S}_t} \exp(q_t\cdot k_{j'}/\sqrt{d})}\, v_j, \qquad |\mathcal{S}_t| \le \text{budget}$$

The subset $\mathcal{S}_t$ is chosen by a small learned **indexer** that
scores candidate tokens cheaply, then takes top-k — the "native sparse
attention" design Qwen3-Next pioneered
([Qwen3-Next blog](https://qwenlm.github.io/blog/qwen3-next/); see also the
lineage from DeepSeek's NSA, [arXiv:2502.11089](https://arxiv.org/abs/2502.11089),
Native Sparse Attention).

> 📐 **Full math walkthrough:** [math_sparse_attention.md](math_sparse_attention.md) — why the subset softmax still sums to 1, the two-level budget bookkeeping, and the savings arithmetic at 262 k context.

## 3. The QSA pipeline in this tree

Files, all under
[`vllm/models/qwen4_exp/nvidia/`](../src/vllm/models/qwen4_exp/nvidia/):

| File | Role |
|---|---|
| [`qsa.py`](../src/vllm/models/qwen4_exp/nvidia/qsa.py) | `Qwen4ExpQSAAttention` (layer), `Qwen4ExpQSAImpl` (forward), `Qwen4ExpQSABackend` / `QSAHiSparseBackend` (vLLM `AttentionBackend`s), metadata builders |
| [`qsa_indexer.py`](../src/vllm/models/qwen4_exp/nvidia/qsa_indexer.py) | the indexer: compressed-key cache, RoPE application (`apply_qsa_rope` — the *exact* 1-D/MRoPE composition so indexer scores match main attention), `qsa_prepare` op |
| [`qsa_hisparse.py`](../src/vllm/models/qwen4_exp/nvidia/qsa_hisparse.py) | hierarchical-sparse metadata (block → token two-level selection) |
| [`ops/qsa.py`](../src/vllm/models/qwen4_exp/nvidia/ops/qsa.py) | Triton kernels: the sparse paged-GQA split-K kernel (p0007's `QUANT` branch lives here) |

```mermaid
flowchart TD
    q["query q_t (current token)"] --> prep["qsa_prepare:<br/>normalize + project indexer keys"]
    kc[("compressed key cache<br/>(per-token, cheap)")] --> score["indexer score<br/>s_j = f(q_t, k̃_j)"]
    prep --> score
    score --> topk["block-level top-k:<br/>block_topk = indexer_budget // block_size<br/>select candidate blocks"]
    topk --> within["within-block selection<br/>→ selected token ids 𝒮ₜ"]
    within --> attn["sparse paged GQA kernel<br/>(split-K Triton, ops/qsa.py):<br/>gather K,V from paged cache by id,<br/>softmax over 𝒮ₜ, PV"]
    kv[("paged KV cache<br/>(BF16, or INT8/FP8 + scales — p0007)")] --> attn
    attn --> o["output o_t"]
```

Reading the code: `block_topk = indexer_budget // block_size` appears in the
metadata builder — the budget is split *hierarchically*: first pick blocks
(cheap, coarse scores from the compressed key cache), then within selected
blocks pick exact tokens (the `HiSparse` two-level scheme). The attention
kernel is a **split-K** design: for short query batches (decode: one query per
request) the K-dimension (selected tokens) is split across CTAs and reduced —
the same memory-bound logic as the [thin GEMM](20-sm80-thin-gemm.md), applied
to attention.

### The RoPE subtlety (worth knowing)

`apply_qsa_rope` deliberately reuses the *main* attention's RoPE composition
(including mrope sections for multimodal positions) for the indexer's keys.
If the indexer's key geometry drifted from the main attention's, indexer
scores would systematically mis-rank tokens and the sparse budget would waste
itself on irrelevant context. This is the kind of correctness detail that
doesn't show up in benchmarks until it does.

## 4. Patch 0007 — quantized KV on the QSA path

Summarized in [11 §3](11-kv-cache-and-caching.md#3-kv-quantization-on-this-build-patch-0007);
the attention-side mechanics:

1. `Qwen4ExpQSANvidiaMetadataBuilder` learns the scale-cache strides
   (`stride_s_block/token/head`).
2. The split-K kernel grows a `QUANT: tl.constexpr` branch: load int8/fp8
   keys/values, widen to the query dtype (exact on sm_80), load the
   per-(token, head) fp32 scales, and apply **K-scale to scores, V-scale to
   probabilities** — valid because a per-token-head scale factors out of the
   head-dim dot product and the softmax weighting.
3. `model_runner` / worker wiring
   ([`vllm/v1/worker/gpu/model_runner.py`](../src/vllm/v1/worker/gpu/model_runner.py),
   [`vllm/v1/worker/utils.py`](../src/vllm/v1/worker/utils.py)) accepts
   `int8_per_token_head` / `fp8_per_token_head` cache dtypes, allocates scale
   caches, and routes copy-on-write to clone scales alongside KV blocks.
4. Upstream's fused-prepare and FP8-decode kernels are bypassed for these
   caches (their layouts differ).

The sm_80 relevance again: **no FP8 MMA exists**, so FP8 here is a *storage*
choice (halves cache bytes exactly like INT8); compute always happens in
BF16 after an exact widening. INT8 is the recommended dtype on Ampere; FP8
buys identical bytes with slightly different rounding behavior.

## 5. Choosing/observing

- Backend selection and QSA wiring are automatic from the model config
  (`Qwen4ExpQSAImpl` registers itself as the attention impl for QSA layers);
  no flag needed.
- KV dtype: set via serve env (`kv_cache_dtype`), see
  [`recipe/serve/awq-pp2.env`](../recipe/serve/awq-pp2.env).
- The `Qwen4ExpQSAHiSparseMetadataBuilder` emits the block tables consumed by
  the kernel; debugging a wrong-output bug usually means dumping
  `block_topk`/selected-ids against a dense reference (the test suite
  [`tests/models/qwen4_exp/`](../src/tests/models/qwen4_exp/) has dense-vs-
  sparse comparison scaffolding).

### Web references

- [Native Sparse Attention / DeepSeek NSA (arXiv:2502.11089)](https://arxiv.org/abs/2502.11089) — selection + sliding-window + compression triplet this scheme descends from.
- [Qwen3-Next blog](https://qwenlm.github.io/blog/qwen3-next/) — QSA-style gated sparse attention at model scale.
- [FlashAttention-2 (arXiv:2307.08691)](https://arxiv.org/abs/2307.08691) — dense baseline on A100.
- [CUTLASS efficient GEMM doc](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html) (split-K discussion) and the [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html).
- [RoPE (arXiv:2104.09864)](https://arxiv.org/abs/2104.09864) and [M-RoPE (Qwen2-VL, arXiv:2409.12191)](https://arxiv.org/abs/2409.12191) — the position-encoding math `apply_qsa_rope` mirrors.
