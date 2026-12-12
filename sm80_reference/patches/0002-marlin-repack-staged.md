# Patch 0002 — VLLM_MARLIN_REPACK_STAGED: free host RAM between modules

[← patch registry](README.md) · [04 · Model loading](../04-model-loading.md)
Patch: [`0002-VLLM_MARLIN_REPACK_STAGED-free-host-RAM-between-modu.patch`](../../patches/0002-VLLM_MARLIN_REPACK_STAGED-free-host-RAM-between-modu.patch)
Files: [`vllm/envs.py`](../../src/vllm/envs.py), [`vllm/model_executor/model_loader/utils.py`](../../src/vllm/model_executor/model_loader/utils.py)

## What

`VLLM_MARLIN_REPACK_STAGED=1`: inside `process_weights_after_loading`, after
each quantized module's repack, run `gc.collect()` and
`torch.cuda.empty_cache()` (and the existing UMA-pressure release).

## Why

Repack transients (esp. with the CPU torch fallback of
[0001](0001-torch-fallback-marlin-repack.md), which holds int64 copies of
expert tensors) leave large amounts of memory in the caching allocator and
Python GC graph. On a **32 GiB host loading a 176 GB checkpoint**, that peaks
host RSS into swap/OOM territory. Staging between modules bounds the peak to
roughly one module's scratch.

## How

```python
if envs.VLLM_MARLIN_REPACK_STAGED:
    import gc
    gc.collect()
    if hasattr(torch.cuda, 'empty_cache'):
        torch.cuda.empty_cache()
```

Env registered in [`vllm/envs.py`](../../src/vllm/envs.py) next to
`VLLM_MARLIN_USE_ATOMIC_ADD`.

## sm_80 relevance

Indirect: sm_80 forces the CPU repack (0001), and the CPU repack is what
consumes host RAM. The host in question (small-RAM mining/CMP boxes) is part
of the sm_80 deployment story.

## Verification

Boot a full PP=2 load with `VLLM_MARLIN_REPACK_STAGED=1` on the 32 GiB host;
watch host RSS stay flat across module boundaries (log line order per module
visible with `SYV_DEBUG_REPACK=1`).

## References

- [Python `gc` docs](https://docs.python.org/3/library/gc.html) · [PyTorch CUDA memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management).
- Chapter: [04 · Model loading §1](../04-model-loading.md).
