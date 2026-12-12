# Patch 0020 — [sm80] FP8 MoE Marlin: use compiled repack, opt-in torch fallback

[← patch registry](README.md) · [06 · Marlin](../06-marlin-and-repack.md)
Patch: [`0020-sm80-FP8-MoE-Marlin-use-compiled-repack-opt-in-torch.patch`](../../patches/0020-sm80-FP8-MoE-Marlin-use-compiled-repack-opt-in-torch.patch)
File: [`marlin_utils_fp8.py`](../../src/vllm/model_executor/layers/quantization/utils/marlin_utils_fp8.py) (+13/−1).

## What

The FP8 MoE expert repack passes `allow_torch_fallback=False` by default
(→ compiled CUDA repack kernel), with `VLLM_FP8_MOE_MARLIN_TORCH_REPACK=1`
restoring the CPU fallback.

## Why

[0001](0001-torch-fallback-marlin-repack.md)'s blanket default had every FP8
MoE expert repacking **on the CPU: ~3.5 minutes** for Qwen4-35B-A3B FP8 (40
layers of experts). The 8-bit repack doesn't trigger the sm_80 crash in this
configuration, and the two paths are **bit-identical** — so the choice is
purely speed.

## How

```python
marlin_qweight = ops.gptq_marlin_repack(
    b_q_weight=qweight, size_k=size_k, size_n=size_n, num_bits=8,
    allow_torch_fallback=os.environ.get("VLLM_FP8_MOE_MARLIN_TORCH_REPACK") == "1",
)
```

## sm_80 relevance

Direct sm_80 history: the fallback existed *because* of sm_80 kernel faults;
this patch re-measures which paths are actually affected and reverts the
default where safe — the FP4 MoE path keeps `allow_torch_fallback=False`
from 0001 (its CPU repack cost ~8.5 min on gpt-oss-120b scale).

## Verification

[`local/check_fp8_moe_repack.py`](../../local/check_fp8_moe_repack.py) —
compiled vs fallback repacks must be bit-identical; load-time comparison.

## References

- Chapter: [06 · Marlin §3](../06-marlin-and-repack.md).
- [0001](0001-torch-fallback-marlin-repack.md) — the fallback this narrows.
