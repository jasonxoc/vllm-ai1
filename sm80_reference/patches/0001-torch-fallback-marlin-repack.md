# Patch 0001 — Torch fallback for GPTQ/FP-Marlin weight repack

[← patch registry](README.md) · [06 · Marlin & repack](../06-marlin-and-repack.md)
Patch: [`0001-Torch-fallback-for-GPTQ-FP-Marlin-weight-repack.patch`](../../patches/0001-Torch-fallback-for-GPTQ-FP-Marlin-weight-repack.patch)
Files: [`vllm/_custom_ops.py`](../../src/vllm/_custom_ops.py), [`marlin_utils_fp4.py`](../../src/vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py)

## What

A pure-PyTorch, bit-exact reimplementation of the CUDA op `_C.gptq_marlin_repack`
for W4A16/W8A16 weights: `_gptq_marlin_repack_torch`. `gptq_marlin_repack()`
routes to it by default for `num_bits in (4, 8)`; the FP4 MoE path opts out
(`allow_torch_fallback=False`).

## Why

The compiled repack kernel **illegal-memory-accesses on sm_80 in this build**
(8-bit confirmed at target load; 4-bit fired in the DFlash2 drafter load after
an 8-bit target — `Xid 31 GRAPHICS VIRT_WRITE`, surfacing at the next API
call; tracked as syv-ai/qwen38-27b-rtx3090#27). The fallback additionally
computes on the **CPU** because GB-scale int64 intermediates on the GPU "churn
sm80 VMM mappings under high device occupancy and trip Xid 31
REGION_VIOLATION". One H2D copy at the end.

## How

Four steps mirroring the reference layout (`marlin_utils_test.py`):

1. **Unpack** int32 → per-weight ints (LSB-first, `pack_factor = 32/num_bits`).
2. **16×16 tile permute**: `reshape(k/16, 16, n/16, 16).permute(0,2,1,3)` —
   the layout the Marlin kernel's shared-memory staging expects.
3. **Fixed interleave** via `get_weight_perm(num_bits)` (same table as the
   compiled kernel).
4. **Repack** to int32, LSB-first.

Env knobs: `SYV_DEBUG_REPACK=1` (stage markers on stderr),
`VLLM_FP4_MARLIN_TORCH_REPACK=1` (force fallback for FP4).

## sm_80 relevance

The whole patch is an sm_80 workaround: the crash is driver/VMM behavior on
these cards, and the CPU path also removes GB-scale GPU scratch from an
already-full device. Cost: minutes of CPU time at load — which is why
[0020](0020-fp8-moe-marlin-compiled-repack.md) later reverts the default for
FP8 MoE, and why [0002](0002-marlin-repack-staged.md) bounds host RAM.

## Verification

Bit-exactness against the compiled kernel is the acceptance criterion (the
fallback "follows marlin_utils_test.py's reference"); FP8-MoE equivalence is
scripted in [`local/check_fp8_moe_repack.py`](../../local/check_fp8_moe_repack.py).

## References

- [Xid errors (NVIDIA)](https://docs.nvidia.com/deploy/xid-errors/index.html) — Xid 31.
- [Marlin paper](https://arxiv.org/abs/2404.02044) · [IST-DASLab/marlin](https://github.com/IST-DASLab/marlin) — the layout being reproduced.
- Chapter: [06 · Marlin & weight repack](../06-marlin-and-repack.md).
