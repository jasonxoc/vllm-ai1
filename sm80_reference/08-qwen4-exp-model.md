# 08 · The Qwen4-Exp model — hybrid attention, MoE, PLE, and the MTP head

[← index](README.md) · prev: [07 · Pipeline parallelism](07-pipeline-parallelism.md) · next: [09 · PLE n-gram embeddings](09-ple-ngram-embeddings.md)

The model this build serves — Qwen3.8-Flash-Next, implemented in-tree as
`qwen4_exp` — is not a plain transformer. It is a **hybrid**: most layers use
linear (GDN) attention, some use full quadratic attention with a *sparse*
variant (QSA), the MLPs are mixture-of-experts, an enormous n-gram embedding
table (PLE) feeds the first layers, residual streams use *hyperconnections*,
and a built-in **MTP head** drafts speculative tokens. Understanding this
chapter is prerequisite to PLE ([09](09-ple-ngram-embeddings.md)), SSD
offload ([10](10-ssd-offload.md)), QSA ([12](12-attention-and-qsa.md)) and
spec decode ([13](13-speculative-decoding.md)).

Main implementation:
[`vllm/models/qwen4_exp/nvidia/model.py`](../src/vllm/models/qwen4_exp/nvidia/model.py)
(`Qwen4ExpModel`, `Qwen4ExpDecoderLayer`, `Qwen4ExpForCausalLM`), with
per-subsystem modules beside it.

---

## 1. The layer stack

```mermaid
flowchart TD
    tok["token ids"] --> emb["token embedding<br/>+ PLE n-gram injection (p0004/p0005)"]
    emb --> L["decoder layers 0…L−1<br/>(split across 2 PP ranks, p0003)"]
    subgraph layer["one Qwen4ExpDecoderLayer"]
        direction TB
        hc1["hyperconnection mix<br/>GatedResidual"] --> which{"attention type?"}
        which -- "linear-attention layers (most)" --> gdn["QwenGatedDeltaNetAttention<br/>(GDN — recurrent state, O(T))"]
        which -- "full-attention layers (some)" --> qsa["Qwen4ExpQSAAttention<br/>(sparse QSA over KV cache, p0007)"]
        hc2["hyperconnection mix"] --> moe["Qwen4ExpSparseMoeBlock / MegaMoeBlock<br/>(router → top-k experts, INT4 Marlin)"]
    end
    L --> norm["final norm"] --> head["LM head (BF16, or W4A16 draft head p0009)"]
    head --> sample["sampler"]
    head -.->|"hidden states also feed"| mtp["MTP draft head (mtp.py)"]
```

## 2. Hybrid attention: GDN layers + QSA layers

**Gated DeltaNet (GDN)** layers are *linear attention*: instead of keeping
every past key/value, they carry a fixed-size matrix state $S \in \mathbb{R}^{d_k \times d_v}$
updated per token:

$$S_t = S_{t-1}\big(\alpha_t (I - \beta_t k_t k_t^\top)\big) + \beta_t k_t v_t^\top,\qquad o_t = q_t^\top S_t$$

with data-dependent decay $\alpha_t$ and write strength $\beta_t$. Cost is
$O(1)$ memory and $O(1)$ time per token — which is why 262 k-token context
fits on 64 GiB cards at all. Implementation:
[`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`](../src/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py)
(vLLM houses linear-attention state under the Mamba umbrella — hence
`MambaBase`, "Mamba-aligned splits" in
[p0012](patches/0012-spec-pad-mamba-splits-mixed-prefill.md)).

> Deep dive: [Gated Delta Networks (arXiv:2412.06464)](https://arxiv.org/abs/2412.06464) ·
> [Qwen3-Next blog post](https://qwenlm.github.io/blog/qwen3-next/) — the hybrid GDN+gated-attention design this model extends.

> 📐 **Full math walkthrough:** [math_gated_delta_net.md](math_gated_delta_net.md) — outer products as tables, the erase/decay/write acts of the update rule, the delta-rule lineage, and a fully worked 2×2 numerical example.

**QSA (sparse full attention)** layers are the retrieval layers: full
attention but each query attends only to a *selected subset* of past keys,
chosen by a learned indexer (`qsa_indexer.py`,
`qsa_hisparse.py`). The attention kernels and their cache formats are the
subject of [12 · Attention & QSA](12-attention-and-qsa.md); patch
[p0007](patches/0007-int8-fp8-kv-cache-qsa.md) adds INT8/FP8 per-token-head
KV quantization to this path.

The mixture matters for *everything else* in the repo:

- KV cache exists only for QSA layers; GDN layers carry constant-size state →
  [11 · KV cache](11-kv-cache-and-caching.md).
- State must be split on Mamba block boundaries when batching changes →
  [p0012](patches/0012-spec-pad-mamba-splits-mixed-prefill.md).
- The PLE layer is itself declared a `MambaBase` hybrid-state layer
  ([`ple_layer.py`](../src/vllm/models/qwen4_exp/nvidia/ple_layer.py):
  `class Qwen4ExpPLELayer(nn.Module, MambaBase)`) — its "state" is the
  short-convolution window over recent n-gram ids.

## 3. Mixture-of-experts

`Qwen4ExpSparseMoeBlock` (subclass of vLLM's `Qwen3NextSparseMoeBlock`) routes
each token to top-$k$ experts through a BF16 gate; expert FFNs are INT4
(AutoRound/GPTQ) and run through the Marlin fused-expert GEMM
([05 §6](05-quantization-fundamentals.md#6-moe-quantization-formats-wna16-and-friends),
[p0006](patches/0006-autoround-gptq-moe-routing.md) fixed routing under
quantization). There's also a "Mega MoE" path
([`mega_moe.py`](../src/vllm/models/qwen4_exp/nvidia/mega_moe.py)) using
DeepGEMM-style expert stacks, and **hyperconnections**
([`hyperconnection.py`](../src/vllm/models/qwen4_exp/nvidia/hyperconnection.py),
`GatedResidual`): instead of one residual stream, the layer stack carries
several and learns gated mixtures — a Qwen3-Next-lineage idea
([hyperconnections, arXiv:2409.19606](https://arxiv.org/abs/2409.19606)).
Note for [p0008](patches/0008-abliteration.md): the abliteration vector must
be projected out of *every residual writer*, which includes the hyperconnection
mix, the expert sum, the PLE value projection, and embeddings.

The "A3B" in checkpoint names = ~3B active parameters per token (sparse MoE);
total params much larger. Active-params-light + INT4 is exactly what makes a
~176 GB checkpoint interactive on two Ampere cards.

## 4. The MTP head

**Multi-Token Prediction**: the model ships with a small draft module that
predicts several tokens ahead; at inference the drafter proposes, the target
verifies in one pass — speculative decoding "for free" because the draft head
was trained alongside the target. Implementation:
[`mtp.py`](../src/vllm/models/qwen4_exp/nvidia/mtp.py)
(`Qwen4ExpMultiTokenPredictor`, `Qwen4ExpMTP`), with three patches:

| Patch | What it does |
|---|---|
| [p0009](patches/0009-w4a16-mtp-draft-head.md) | `VLLM_MTP_DRAFT_HEAD_PATH`: drafter loads its **own W4A16 Marlin lm_head** from a packed GPTQ file instead of sharing the target's BF16 head — saves VRAM/bandwidth per draft step |
| [p0010](patches/0010-aux-hidden-state-taps.md) | exposes selected layers' hidden states (carried across PP in `IntermediateTensors`) so external **DFlash/EAGLE3 drafters** can tap them; adds `method=dflash` |
| [p0011](patches/0011-mtp-ngram-lookup-frontend.md) | n-gram lookup front-end: when a request has a recent n-gram match, draft by *copying* the match and skip MTP entirely |

Full mechanics in [13 · Speculative decoding](13-speculative-decoding.md).

## 5. Multimodal wrapper

`Qwen4ExpForConditionalGeneration` (in the same
[`model.py`](../src/vllm/models/qwen4_exp/nvidia/model.py)) wraps the text
model with vision processing (`Qwen4ExpProcessingInfo` extends
`Qwen3VLProcessingInfo` — mrope positions via
`MRotaryEmbedding`). The image/video path feeds embeddings into the same
stack; the PP story for multimodal weights (vision tower on first stage only)
parallels [p0016](patches/0016-nemotronh-vl-pp.md).

## 6. State management glue

Because the model mixes KV-cache layers (QSA), fixed-size recurrent state
(GDN/PLE), and PP, its state bookkeeping is custom:
[`model_state.py`](../src/vllm/models/qwen4_exp/nvidia/model_state.py)
(`Qwen4ExpModelState(MambaHybridModelState)`) computes state shapes/dtypes and
copy functions (for copy-on-write / preemption save-restore), and
[`vllm/v1/worker/utils.py`](../src/vllm/v1/worker/utils.py) wires it into the
worker — this file is touched by [p0004](patches/0004-allow-pp-with-ple.md),
[p0007](patches/0007-int8-fp8-kv-cache-qsa.md) and the loader patches.

```mermaid
flowchart LR
    subgraph per_request_state["Per-request state (hybrid)"]
        kv["QSA layers:<br/>paged KV blocks<br/>(INT8, p0007)"]
        gdnst["GDN layers:<br/>fixed S matrix per layer"]
        plest["PLE layer:<br/>short-conv window"]
    end
    kv & gdnst & plest --> mstm["Qwen4ExpModelState<br/>model_state.py"]
    mstm -->|"alloc / CoW copy / save-restore"| kvcm["vLLM KV cache manager<br/>[11](11-kv-cache-and-caching.md)"]
```

### Web references

- [Qwen3-Next: exciting architectural updates (Qwen blog)](https://qwenlm.github.io/blog/qwen3-next/) — GDN + sparse attention + high-sparsity MoE lineage.
- [Gated Delta Networks (arXiv:2412.06464)](https://arxiv.org/abs/2412.06464) — the linear-attention math above.
- [Hyper-Connections (arXiv:2409.19606)](https://arxiv.org/abs/2409.19606).
- [DeepSeek-V3 MTP (arXiv:2412.19437)](https://arxiv.org/abs/2412.19437) §1.5 & Appendix — multi-token prediction training/objective.
- [Qwen3.8-Flash-Next on Hugging Face](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) and the AutoRound 3 bpw + MTP checkpoints listed in [iiusi0n/README.md](../iiusi0n/README.md).
- [vLLM hybrid-model support docs](https://docs.vllm.ai/en/latest/) (Mamba/hybrid KV cache coordination).
