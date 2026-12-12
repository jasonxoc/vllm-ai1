# Patch 0009 — Optional W4A16 MTP draft head (VLLM_MTP_DRAFT_HEAD_PATH)

[← patch registry](README.md) · [13 · Speculative decoding](../13-speculative-decoding.md)
Patch: [`0009-Optional-W4A16-MTP-draft-head-VLLM_MTP_DRAFT_HEAD_PA.patch`](../../patches/0009-Optional-W4A16-MTP-draft-head-VLLM_MTP_DRAFT_HEAD_PA.patch)
Files: [`mtp.py`](../../src/vllm/models/qwen4_exp/nvidia/mtp.py), [`spec_decode/eagle/utils.py`](../../src/vllm/v1/worker/gpu/spec_decode/eagle/utils.py).

## What

`VLLM_MTP_DRAFT_HEAD_PATH=/path/packed.gptq`: the MTP drafter keeps its **own
Marlin W4A16 `lm_head`** (4-bit, group 128, GPTQ layout —
`_QuantDraftHeadConfig`, `_D1AutoGPTQConfig`/`_D1AutoGPTQLinearMethod`) instead
of adopting the target's BF16 head after loading.

## Why

Default: every draft step pays a full **248320×2560 BF16 GEMV ≈ 1.27 GiB of
weight reads** for the head alone — on a bandwidth-bound Ampere card that
rivals a whole decoder layer's cost, per draft token. W4A16 cuts that ~4×.
(Asgard patch D1, from AlexBrandes/vllm `14457f89e`.)

## How

- `_QuantDraftHeadConfig`: always-quantized config (name `auto_gptq`,
  act dtypes fp16/bf16) so the drafter's head goes through the standard
  GPTQ-Marlin linear path ([06](../06-marlin-and-repack.md)).
- `_remap_mtp_weight_name` / `_make_draft_vllm_config`: map the packed GPTQ
  file's tensors into the drafter's config; `_remap_ignored_layers` /
  `_remap_quantized_layers` keep layer-id bookkeeping straight (interacts
  with [0006](0006-autoround-gptq-moe-routing.md)'s remaps).
- Drafter wiring in `spec_decode/eagle/utils.py` (the autoregressive
  speculator framework reuses the EAGLE utils).

## sm_80 relevance

Direct: the win is bandwidth (decode is bandwidth-bound on sm_80,
[03](../03-sm80-ampere-ga100.md)); Marlin W4A16 is the sm_80-native kernel
for it.

## Verification

Spec-decode acceptance unchanged (head quality affects acceptance — watch
`spec_decode` metrics); draft-step latency down; boot log shows the drafter
head as quantized.

## References

- Chapter: [13 · Speculative decoding §3](../13-speculative-decoding.md).
- Marlin: [06](../06-marlin-and-repack.md). GPTQ format: [05](../05-quantization-fundamentals.md).
