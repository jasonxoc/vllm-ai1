# 04 · Model loading — from checkpoint bytes to VRAM tensors

[← index](README.md) · prev: [03 · sm_80 / Ampere GA100](03-sm80-ampere-ga100.md) · next: [05 · Quantization fundamentals](05-quantization-fundamentals.md)

Loading a 176 GB checkpoint onto two 64 GiB GPUs is not "read file, copy
tensor". In vLLM it is a pipeline of transformations, and three of this
build's patches ([p0002](patches/0002-marlin-repack-staged.md),
[p0003](patches/0003-skip-other-pp-stage-weights.md), and the PLE-specific
paths of [p0005](patches/0005-ple-ssd-offload.md)) modify it directly. This
chapter walks the whole path.

---

## 1. The loading pipeline

```mermaid
flowchart TD
    cfg["config.json → ModelConfig<br/>architecture, quantization config,<br/>dtype, KV dtype, PP partition"]
    cfg --> loader["BaseModelLoader.get_model()<br/>vllm/model_executor/model_loader/base_loader.py"]
    loader --> model["Instantiate model skeleton<br/>params on meta device (no memory yet)"]
    model --> it["Weight iterator<br/>DefaultModelLoader._get_weights_iterator<br/>vllm/model_executor/model_loader/default_loader.py"]
    it --> filt["Per-rank filtering:<br/>• PP layer-range filter (p0003)<br/>• expert-parallel filter<br/>• PLE/MTP special cases"]
    filt --> map["Weight mapping: checkpoint name<br/>→ vLLM parameter name<br/>(packed_modules_mapping, etc.)"]
    map --> wt["weight_loader() per Parameter<br/>shard across TP, de/repack, quantize"]
    wt --> pw["model.process_weights_after_loading()<br/>kernel-specific repack<br/>+ VLLM_MARLIN_REPACK_STAGED (p0002)"]
    pw --> ready["Model ready on device"]
```

The pieces, in prose:

### The config decides everything first

`ModelConfig` (in
[`vllm/config/model.py`](../src/vllm/config/model.py)) reads `config.json`
and resolves: the model architecture class (here the Qwen4-Exp implementation
in [`vllm/models/qwen4_exp/`](../src/vllm/models/qwen4_exp/)), the
`QuantizationConfig` (here GPTQ/AutoRound →
[`vllm/model_executor/layers/quantization/auto_gptq.py`](../src/vllm/model_executor/layers/quantization/auto_gptq.py)
and friends — see [05](05-quantization-fundamentals.md)), and how layers split
across pipeline stages (`get_pp_indices`, honoring `VLLM_PP_LAYER_PARTITION`).

### Meta-device instantiation, then real weights

vLLM creates the `nn.Module` tree with parameters on PyTorch's **meta
device** — tensors that have shape/dtype but no storage, costing zero bytes.
Weights are then *streamed in* one at a time from the checkpoint and copied
into their final destination. The iterator lives in
[`default_loader.py`](../src/vllm/model_executor/model_loader/default_loader.py);
it opens the `.safetensors` files listed in the model's index and yields
`(name, tensor)` pairs.

Safetensors matters here: unlike pickle-based `.bin` checkpoints, it is a
flat format with a header (name → dtype/shape/offsets) that allows
**memory-mapped, random-access reads of individual tensors without loading
the file** ([safetensors docs](https://huggingface.co/docs/safetensors/index)).
That's what makes "read only the tensors this rank owns" cheap — the raw idea
of patch [p0003](patches/0003-skip-other-pp-stage-weights.md).

### `weight_loader` — the per-parameter custom logic

Every vLLM quantized/parallel layer implements `weight_loader(param,
loaded_weight, ...)`. This is where:

- a TP-sharded checkpoint column is sliced for this rank,
- GPTQ's packed `qweight`/`qzeros`/`scales` are unpacked/rearranged
  ([06 · Marlin repack](06-marlin-and-repack.md)),
- KV-scale tensors are created (patch [p0007](patches/0007-int8-fp8-kv-cache-qsa.md)
  adds scale caches for the QSA path),
- the PLE table is either allocated in VRAM or *declared* as SSD-backed
  (patch [p0005](patches/0005-ple-ssd-offload.md):
  [`ple_ssd_weights_iterator`](../src/vllm/models/qwen4_exp/nvidia/ple_ssd.py)
  yields placeholders without touching the 95 GiB of table bytes at all).

### `process_weights_after_loading` — the final repack

After all weights land, each quantized module gets a final pass to build the
exact layout its kernel wants (e.g. Marlin's tile-interleaved weight order).
Patch [p0002](patches/0002-marlin-repack-staged.md) hooks here: with
`VLLM_MARLIN_REPACK_STAGED=1`, it runs `gc.collect()` +
`torch.cuda.empty_cache()`-style host-RAM release **between modules**, so a
176 GB checkpoint can be repacked on a host with only 32 GiB of RAM. Host RAM
is consumed because the Marlin torch fallback ([p0001](patches/0001-torch-fallback-marlin-repack.md))
repacks on the CPU; even the compiled path holds several expert tensors live
at once. The change is in
[`vllm/model_executor/model_loader/utils.py`](../src/vllm/model_executor/model_loader/utils.py)
+ [`vllm/envs.py`](../src/vllm/envs.py).

---

## 2. The PP weight filter (patch 0003) — the big one

**Problem.** With pipeline parallel = 2, rank 0 owns layers `0…L/2` and rank 1
owns `L/2…L`. Upstream vLLM had each rank *read every tensor in the
checkpoint* and discard the ones it didn't need. On NVMe that's 2× the reads
of a 176 GB model — minutes of pure waste at boot, per rank.

**Fix.** Before reading, the iterator now knows which layer indices belong to
*this* rank and skips foreign tensors — including `mtp.*` tensors on every
rank but the last (the MTP draft head only runs on the final stage). The
logic computes the local layer range from `get_pp_indices` (which honors
`VLLM_PP_LAYER_PARTITION`, so uneven splits like "30/22 layers" work) and
filters in [`default_loader.py`](../src/vllm/model_executor/model_loader/default_loader.py)
and [`ep_weight_filter.py`](../src/vllm/model_executor/model_loader/ep_weight_filter.py).

```mermaid
flowchart LR
    idx["safetensors index<br/>model-00001…0000N.safetensors"]
    idx --> r0{"tensor's layer id in<br/>rank 0's range?"}
    idx --> r1{"… rank 1's range?"}
    r0 -- yes --> load0["mmap + copy to GPU 0"]
    r0 -- no --> skip0["seek past it —<br/>no page cache pollution"]
    r1 -- yes --> load1["mmap + copy to GPU 1"]
    r1 -- "no (or mtp.* and rank≠last)" --> skip1["skip"]
```

Patch [p0017](patches/0017-mistral-eagle-under-pp.md) later fixes a subtle bug
in this filter: the *drafter* (speculative-decoding draft model) overwrites
`vllm_config.model_config` with its own config, so the filter mistook the
drafter for the target and applied the target's 60-layer partition to the
drafter's 2 layers. The fix takes the target config from
`speculative_config.target_model_config`.

> Background: vLLM's [model loader design](https://docs.vllm.ai/en/latest/api/vllm/model_executor/model_loader/)
> and [safetensors format spec](https://github.com/huggingface/safetensors/blob/main/bindings/python/README.md).

---

## 3. Memory accounting during load

A useful mental budget for one rank of this build:

| Component | Size (order) | Where it lives |
|---|---|---|
| This rank's transformer layers, INT4-quantized | tens of GB | VRAM |
| KV cache pool (262 k ctx, INT8 on QSA path) | remaining VRAM after weights | VRAM (preallocated, see [11](11-kv-cache-and-caching.md)) |
| PLE table | 95.37 GiB | **NVMe** (never in VRAM; rows streamed on demand, [10](10-ssd-offload.md)) |
| CUDA graphs + activations + workspace | 1–3 GB | VRAM |
| Host RAM during load (repack scratch) | bounded by p0002 | RAM |

vLLM computes the KV-cache budget at startup: profile peak activation memory
with a dummy forward, then allocate `VRAM − (weights + activations + graphs)`
to the block pool. That's
[`vllm/v1/core/kv_cache_utils.py`](../src/vllm/v1/core/kv_cache_utils.py)
and the worker's `determine_available_memory` path; details in
[11 · KV cache](11-kv-cache-and-caching.md).

---

## 4. Reading the code

Suggested order through the source (all relative to
[`../src/`](../src/)):

1. [`vllm/model_executor/model_loader/base_loader.py`](../src/vllm/model_executor/model_loader/base_loader.py) — the `get_model` skeleton.
2. [`vllm/model_executor/model_loader/default_loader.py`](../src/vllm/model_executor/model_loader/default_loader.py) — the iterator + p0003 filter (search for the patch comments).
3. [`vllm/model_executor/model_loader/weight_utils.py`](../src/vllm/model_executor/model_loader/weight_utils.py) — safetensors opening, `weights_iterator` primitives.
4. [`vllm/model_executor/models/utils.py`](../src/vllm/model_executor/models/utils.py) — `AutoWeightsLoader`, which dispatches checkpoint names to module `weight_loader`s.
5. The model's own loader: [`vllm/models/qwen4_exp/nvidia/model.py`](../src/vllm/models/qwen4_exp/nvidia/model.py) (`load_weights`) and [`ple_ssd.py`](../src/vllm/models/qwen4_exp/nvidia/ple_ssd.py) (`ple_ssd_weights_iterator`).

### Web references

- [Hugging Face: safetensors](https://huggingface.co/docs/safetensors/index) — why mmap + header-indexed reads beat pickle.
- [PyTorch: meta device / `torch.device('meta')`](https://pytorch.org/docs/stable/meta.html) — zero-cost skeletons.
- [vLLM: how weight loading works (source guide)](https://docs.vllm.ai/en/latest/api/vllm/model_executor/model_loader/).
- [Memory-mapped I/O explained](https://developer.ibm.com/articles/l-mmap/) — the OS mechanism under safetensors reads.
