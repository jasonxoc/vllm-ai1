# 09 · PLE — the 95 GiB n-gram embedding table

[← index](README.md) · prev: [08 · Qwen4-Exp model](08-qwen4-exp-model.md) · next: [10 · SSD offload](10-ssd-offload.md)

**PLE** ("predicted/per-layer embedding" — the code calls it
*n-gram embedding*, `ngram_embedding`) is the single largest object in this
system: a **95.37 GiB lookup table** mapping recent-token n-gram ids to
embedding vectors, injected into the model at the PLE layer. It does not fit
in 64 GiB of VRAM *and* coexist with weights + KV cache, so this build keeps
it on NVMe and streams rows on demand
([10](10-ssd-offload.md), patch
[p0005](patches/0005-ple-ssd-offload.md)). This chapter explains what it is
and why a model would want one.

---

## 1. The idea: embeddings that read the recent past as *strings*

A transformer's token embedding $E[x_t]$ knows only the current token. But
much of language is *exact repetition*: names, code identifiers, quoted text,
numbers, formatting. An n-gram embedding table adds a second, enormous
vocabulary over **short token sequences**:

1. From the recent context, form n-gram keys — e.g. the last 2, 3, 4… tokens
   (`ngram_context`), hashed/split across several *heads* with different
   orders (see `heads_per_ngram`, `ngram_heads_vocab_sizes` in
   [`ple_ngram_ids`](../src/vllm/models/qwen4_exp/common/ops/ple.py)).
2. Look each key up in the table → embedding vectors.
3. Project (per-layer norm + value projection,
   [`Qwen4ExpPLELayer`](../src/vllm/models/qwen4_exp/nvidia/ple_layer.py))
   and **add into the hidden state** at the PLE layer.

Mathematically the PLE layer contributes

$$h \leftarrow h + W_v \,\mathrm{Norm}\big(\mathrm{concat}_j\, T[\mathrm{key}_j]\big)$$

where $T$ is the table with $N$ rows ($N \cdot d_{\text{emb}} \cdot 2\ \text{bytes} = 95.37$ GiB
in BF16 — hundreds of millions of rows) and $\mathrm{key}_j$ are the
per-head n-gram ids computed by `ple_ngram_ids`. A short convolution
(`norm_conv`, the layer's "Mamba state") smooths the injection over a few
positions.

> 📐 **Full math walkthrough:** [math_ple_ngram_embedding.md](math_ple_ngram_embedding.md) — lookup-as-matrix-multiplication (the one-hot trick), the formula read left-to-right, and why the access pattern tolerates NVMe.

**Why bother?** It's a memory-augmented model: the table is a learned
*content-addressable cache of surface forms*. Exact repeats — which dominate
agent transcripts, RAG output, and code — get a rich, directly-learned
representation instead of being reconstructed compositionally by the network.
It's the same family of idea as kNN-LM ("generalization through memory",
[Kandle et al., arXiv:1911.00172](https://arxiv.org/abs/1911.00172)) and the
"n-gram/lexicon embeddings" line of work, scaled to transformer pretraining;
Qwen3-Next/Qwen3.8 popularized the in-architecture version
([Qwen3-Next blog](https://qwenlm.github.io/blog/qwen3-next/)).

The practical consequence for *serving*: the table is **read-only, sparse,
and hot-set-small**. Most decode steps touch a small set of rows (the current
n-grams), which is precisely the access pattern that tolerates SSD latency if
you prefetch — the observation patch 0005 is built on.

## 2. Storage backends — one interface, many tiers

[`common/ngram_embedding.py`](../src/vllm/models/qwen4_exp/common/ngram_embedding.py)
and [`nvidia/ngram_embedding.py`](../src/vllm/models/qwen4_exp/nvidia/ngram_embedding.py)
define a ladder of `Qwen4ExpPLE*Embedding` classes:

| Class | Storage | When used |
|---|---|---|
| `Qwen4ExpPLEDeviceEmbedding` | VRAM | table fits (single-GPU fat cards) |
| `Qwen4ExpPLEPinnedHostEmbedding` | pinned host RAM, accessed via **UVA** (zero-copy from kernels) | host-RAM-rich, VRAM-poor |
| `Qwen4ExpPLESharedHostEmbedding` / `HostMemoryEmbedding` / `HostStagedEmbedding` | host RAM variants ([`host_staged_embedding.py`](../src/vllm/models/qwen4_exp/nvidia/host_staged_embedding.py)) with staging buffers | same, staged |
| `Qwen4ExpPLEDiskOffloadEmbedding` | **NVMe**, async row reads | this build ([p0005](patches/0005-ple-ssd-offload.md)) |
| quantized methods (`Fp8`, `NvFp4`, `Unquantized`) | table dtype/quant | checkpoints with FP8/FP4 tables (the loader picks by header dtype: BF16 or F8_E4M3) |

The selection happens from `additional_config: ple_ssd_offload` (or host
variants) in the serve env; the table shards are recognized by tensor name
(`.ngram_embedding.shard_*`) in the safetensors index.

## 3. Pipeline-parallel placement (patch 0004)

Under PP=2, only **rank 0** may host the PLE layer(s) — the table's rows are
prefetched on rank 0 and the injection happens inside rank 0's slab. Upstream
refused PP>1 outright; [p0004](patches/0004-allow-pp-with-ple.md) checks
*placement* instead (all PLE layers on rank 0) and skips the PLE layer's
nonexistent KV-cache group under PP>1
([`model_state.py`](../src/vllm/models/qwen4_exp/nvidia/model_state.py),
[`vllm/v1/worker/utils.py`](../src/vllm/v1/worker/utils.py); upstream
[vllm#54709](https://github.com/vllm-project/vllm/issues/54709)).

## 4. Quantization interactions (patch 0006)

The PLE must stay **unquantized**: it is already the memory problem, and its
lookup output feeds norms/projections that expect BF16.
[p0006](patches/0006-autoround-gptq-moe-routing.md) adds the guard in
[`common/ngram_embedding.py`](../src/vllm/models/qwen4_exp/common/ngram_embedding.py)
so `MoeWNA16`/INC configs never claim PLE tensors (the router-gate and PLE
both live in `modules_to_not_convert`).

## 5. How a lookup flows at runtime

```mermaid
sequenceDiagram
    participant S as scheduler/worker
    participant N as ple_ngram_ids kernel
    participant P as PLE layer (rank 0)
    participant SSD as ple_ssd.PLESSDTable
    participant D as NVMe

    S->>N: new token ids + recent context
    N->>N: compute per-head n-gram keys (int64 ids)
    Note over P: previous layer still computing:<br/>start_prefetch(keys) — async rows in flight
    P->>SSD: start_prefetch(ngram_ids)
    SSD->>D: Linux AIO reads (io_submit, depth ≤ 4096)
    Note over P: … decoder layer runs …
    P->>SSD: finalize_prefetch(total_tokens)
    SSD-->>P: BF16 rows (H2D copies done, events synced)
    P->>P: norm + value projection + conv<br/>→ added into hidden states
```

The overlap — issue reads *while the preceding decoder layer computes* — is
the latency-hiding trick: a 95 GiB table read randomly would stall everything;
read ~µs-sized rows tens-of-µs ahead and the stall vanishes into compute.
Full mechanics, the C helper, and prefetch bookkeeping: [10 · SSD offload](10-ssd-offload.md).

## 6. Tests & reference

- Unit tests: [`tests/models/qwen4_exp/test_ple.py`](../src/tests/models/qwen4_exp/test_ple.py)
  (added/extended by [p0005](patches/0005-ple-ssd-offload.md)) — covers id
  computation, backend selection, SSD reads.
- The single-GPU write-up with measured numbers:
  [iiusi0n/docs/IMPLEMENTATION.md](../iiusi0n/docs/IMPLEMENTATION.md).

### Web references

- [kNN-LM: Generalization through Memory (arXiv:1911.00172)](https://arxiv.org/abs/1911.00172) — the memory-augmented LM lineage.
- [Qwen3-Next blog](https://qwenlm.github.io/blog/qwen3-next/) — architectural family context.
- [Memory-augmented transformers survey (arXiv:2405.06228)](https://arxiv.org/abs/2405.06228) — broader context for learned lookup tables in neural LMs.
- [Unified Virtual Addressing (CUDA runtime docs)](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#unified-virtual-address-management) — how pinned-host tables are read by kernels zero-copy.
