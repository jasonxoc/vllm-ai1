# 11 · KV cache & caching — paged attention, prefix caching, KV quantization

[← index](README.md) · prev: [10 · SSD offload](10-ssd-offload.md) · next: [12 · Attention & QSA](12-attention-and-qsa.md)

"Caching" in vLLM is really **three** distinct systems that this chapter
separates:

1. **The KV cache itself** — paged memory for attention keys/values (what
   makes long context feasible),
2. **Prefix caching** — reusing computed KV across requests that share a
   prompt prefix (what makes agents cheap),
3. **KV quantization** — storing the cache in fewer bytes
   (patch [p0007](patches/0007-int8-fp8-kv-cache-qsa.md) here).

Plus, on the periphery: CPU/disk KV *offload* tiers for swap/reuse
([`vllm/v1/kv_offload/`](../src/vllm/v1/kv_offload/) — see its
[ARCHITECTURE.md](../src/vllm/v1/kv_offload/ARCHITECTURE.md)), which this
build leaves at defaults.

---

## 1. Why the KV cache exists

From [02](02-how-vllm-runs-inference.md): decode step $t$ needs $K,V$ for all
$t$ previous tokens. Recomputing them each step is $O(t^2)$ work per token.
Storing them makes decode $O(t)$ — but now memory management becomes the
problem: how do you allocate growing, variable-length, *shared* buffers for
thousands of requests on a fixed GPU?

**PagedAttention** (Kwon et al., [arXiv:2309.06180](https://arxiv.org/abs/2309.06180))
answers with OS-style paging: the cache is one big preallocated tensor shaped
like `[num_blocks, block_size, n_kv_heads, head_dim]` (×2 for K and V, ×num
layers via separate groups), and each request holds a *block table* mapping
its logical positions → physical blocks. Benefits: zero fragmentation,
block-level sharing, and preemption that's just "free the blocks".

```mermaid
flowchart LR
    subgraph pool["KV block pool — one big VRAM tensor"]
        b0["blk 0"]:::used --- b1["blk 1"]:::free --- b2["blk 2"]:::used --- b3["blk 3"]:::used --- b4["blk 4"]:::free
    end
    subgraph reqA["request A block table"]
        a0["pos 0–15 → blk 0"] --- a1["pos 16–31 → blk 2"] --- a2["pos 32–47 → blk 3"]
    end
    subgraph reqB["request B (shares A's prefix!)"]
        b0t["pos 0–15 → blk 0 (shared, CoW)"] --- b1t["pos 16–31 → blk 4"]
    end
    reqA -.-> pool
    reqB -.-> pool
    classDef used fill:#9f9,stroke:#393
    classDef free fill:#eee,stroke:#999
```

Code map:

| Piece | File |
|---|---|
| Manager (allocate/free/get-computed) | [`vllm/v1/core/kv_cache_manager.py`](../src/vllm/v1/core/kv_cache_manager.py) — `KVCacheManager` |
| Block pool (refcounted free list) | [`vllm/v1/core/block_pool.py`](../src/vllm/v1/core/block_pool.py) |
| Per-cache-type logic (full attn, mamba, sliding) | [`vllm/v1/core/single_type_kv_cache_manager.py`](../src/vllm/v1/core/single_type_kv_cache_manager.py) |
| Sizing: how many blocks fit | [`vllm/v1/core/kv_cache_utils.py`](../src/vllm/v1/core/kv_cache_utils.py) (memory profiling at boot) |
| Hybrid-group planning (this model!) | [`vllm/v1/core/kv_cache_config_builder.py`](../src/vllm/v1/core/kv_cache_config_builder.py), [`kv_cache_planning.py`](../src/vllm/v1/core/kv_cache_planning.py) |
| Block tables on GPU | [`vllm/v1/worker/gpu/block_table.py`](../src/vllm/v1/worker/gpu/block_table.py) |
| Attention metadata per step | [`vllm/v1/worker/gpu/attn_utils.py`](../src/vllm/v1/worker/gpu/attn_utils.py) |

> Deep dive: [vLLM/PagedAttention paper (arXiv:2309.06180)](https://arxiv.org/abs/2309.06180) ·
> [vLLM blog: "Cost of attention"](https://blog.vllm.ai/2023/06/20/attention.html) —
> the memory math that motivates paging.

## 2. Prefix caching

Agents resend the same system prompt + tool definitions + history on every
turn. Prefix caching hashes each block's token content (chained: each hash
covers the prefix, so equality ⇒ identical prefix) and reuses matching blocks
across requests:

```mermaid
flowchart TD
    r1["request 1:<br/>sys + tools + history₁ + new₁"] --> h["hash chain over blocks"]
    r2["request 2:<br/>sys + tools + history₁ + new₂"] --> h
    h --> hit["blocks for sys+tools+history₁<br/>already in pool (refcount++)"]
    hit --> work["only new₂ needs prefill compute"]
```

- Lookup entry point: `KVCacheManager.get_computed_blocks(...)` in
  [`kv_cache_manager.py`](../src/vllm/v1/core/kv_cache_manager.py); the
  scheduler calls it at admission and again for each chunk.
- Shared blocks are **copy-on-write**: if request 1 later diverges inside a
  shared block, that block is copied before writing
  ([`block_pool.py`](../src/vllm/v1/core/block_pool.py)).
- The Qwen4-Exp model is **hybrid**: only the QSA (full-attention) layers have
  KV blocks; GDN/PLE layers carry fixed-size state. The manager therefore
  runs multiple "cache groups" and probes the *full-attention groups* for
  prefix hits (`prefix_probe_group_ids` in the manager), while mamba-style
  state gets its own (optionally checkpointed) prefix mechanism
  (`enable_mamba_shared_prefix_checkpoint`, `MambaManager`). This is also why
  [p0012](patches/0012-spec-pad-mamba-splits-mixed-prefill.md) must split
  batches on the *Mamba block grid* — a partial prefill leaves GDN state
  mid-block unless splits align.
- Cache hit accounting shows up as `prefix_cache_stats` and in the API's
  `prompt_tokens_details.cached_tokens`.

The idea predates vLLM in SGLang's RadixAttention
([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) — same economics:
the prefix tree's leaves are KV blocks.

> Deep dive: [SGLang/RadixAttention paper](https://arxiv.org/abs/2312.07104) ·
> [vLLM automatic prefix caching docs](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html).

## 3. KV quantization on this build (patch 0007)

With 262 k-token contexts and only 64 GiB per card, KV bytes are the
scarcest resource after weights. Upstream supports FP8 KV on Ada+; **sm_80
has no FP8 tensor cores**, so this build's QSA sparse-attention path got
custom **INT8 / FP8-as-storage, per-(token, head)** KV quantization
([p0007](patches/0007-int8-fp8-kv-cache-qsa.md)):

$$k^{q}_{t,h,:} = \mathrm{round}(k_{t,h,:}/s_{t,h}),\quad s_{t,h}\in\mathbb{R}^{+}\ (\text{fp32})$$

- **Granularity: per token, per head** (not per tensor, not per channel):
  attention sinks and RoPE'd channels have per-position outliers, and
  per-head scales capture most of the damage at $2$ fp32 scales per token
  (K and V) — ~1/64 the size of a BF16 token row at typical head dims.

  > 📐 **Full math walkthrough:** [math_kv_quantization.md](math_kv_quantization.md) — the quantizer's ruler, per-token-head granularity arithmetic, the overhead table, why scales-outside-pages forces copy-on-write obligations, and the exact scale-after-dot algebra.
- **Scales live outside the KV pages**: separate fp32 scale caches
  ([`vllm/v1/worker/utils.py`](../src/vllm/v1/worker/utils.py) allocates
  them; names remapped in `model.py::_remap_qsa_cache_scale_name`). They must
  **follow copy-on-write block copies** (the patch's "K1" fix): when a shared
  block is cloned, its scale rows are cloned too.
- **Store path** quantizes inside the core attention-store kernel
  (`set_default_quant_scales`, ops in
  [`vllm/models/qwen4_exp/nvidia/ops/qsa.py`](../src/vllm/models/qwen4_exp/nvidia/ops/qsa.py)).
- **Load path**: the QSA sparse paged-GQA split-K Triton kernel gained a
  `QUANT` branch that widens int8/fp8 → BF16 in-kernel (native on sm_80) and
  applies the K-scale to the *scores* and V-scale to the *probabilities* —
  mathematically exact because scales are per selected token:

$$\mathrm{score}_{t} = (q\cdot k^{q}_t)\cdot s^{K}_t, \qquad o = \sum_t p_t\, v^{q}_t \cdot s^{V}_t$$

  (Scale-after-dot works only because the scale is constant across the head
  dim for that token — which per-token-head granularity guarantees.)
- The fused prepare kernel and the fp8 decode kernel are **bypassed** for
  these caches (they assume upstream's per-tensor/per-channel layouts).

```mermaid
flowchart LR
    subgraph store["write (prefill/decode append)"]
        k1["K,V BF16"] --> qk["quant kernel:<br/>per (token,head) scale s<br/>store int8 + fp32 s"]
    end
    subgraph cache["caches"]
        kvpg[("KV pages int8/fp8")]
        scpg[("scale caches fp32<br/>(CoW-tracked, p0007 K1)")]
    end
    subgraph read["read (QSA split-K kernel)"]
        kvpg --> w["widen int8/fp8 → BF16 in-kernel"]
        scpg --> w
        w --> dot["scores × sK, probs × sV"]
    end
```

Why INT8 (not FP8) is the safe default on Ampere: INT8 `mma` and int8→bf16
widening are first-class sm_80 instructions, while FP8 is only a *storage*
format here (widened exactly, never fed to an FP8 MMA — the kernel comments
note sm_89/sm_120 can do FP8 `mma.sync`, sm_80 cannot, and sm_90/100 need
wgmma tiles too large for the kernel's `BLOCK_M`).

Enable via cache dtype config
(`kv_cache_dtype: int8` / `fp8` on the QSA path); the worker's cache-spec
builder in [`vllm/v1/worker/utils.py`](../src/vllm/v1/worker/utils.py) accepts
`int8_per_token_head` / `fp8_per_token_head`.

> Deep dive: [Quantized KV cache survey (arXiv:2401.18079, "KVQuant")](https://arxiv.org/abs/2401.18079) ·
> [vLLM FP8 KV cache docs](https://docs.vllm.ai/en/latest/features/quantization/kv_cache.html) ·
> [Triton `tl.dot` dtype rules](https://triton-lang.org/main/python-api/triton.language.html#triton.language.dot).

## 4. Eviction, preemption, offload tiers

- **Eviction**: when the free list empties, the LRU tail of unreferenced
  blocks is reclaimed (prefix-cache blocks are evictable; running requests'
  blocks are pinned by refcount).
- **Preemption**: a running request that can't get blocks is preempted —
  either recomputed later or its blocks swapped out; the scheduler records it
  ([`scheduler.py`](../src/vllm/v1/core/sched/scheduler.py)).
- **Offload tiers** (`--kv-offload` family): CPU/disk copies of evicted KV for
  later rehydrate — implemented in
  [`vllm/v1/kv_offload/`](../src/vllm/v1/kv_offload/) (see its
  ARCHITECTURE.md) and
  [`vllm/v1/simple_kv_offload/`](../src/vllm/v1/simple_kv_offload/). Not
  enabled in the production profiles here, but the hooks are why the block
  manager's refcounting is connector-friendly.

### Web references

- [PagedAttention / vLLM paper (arXiv:2309.06180)](https://arxiv.org/abs/2309.06180).
- [RadixAttention / SGLang (arXiv:2312.07104)](https://arxiv.org/abs/2312.07104) — prefix-tree KV reuse.
- [vLLM automatic prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html).
- [FlashAttention-2 (arXiv:2307.08691)](https://arxiv.org/abs/2307.08691) — the compute-side companion to paging.
- [KV cache quantization discussion (vLLM issue #5881)](https://github.com/vllm-project/vllm/issues/5881) — community context for KV quantization; search the repo for "per_token_head" to trace implementations.
