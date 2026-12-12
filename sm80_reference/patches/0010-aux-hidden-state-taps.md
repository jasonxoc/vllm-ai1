# Patch 0010 — Aux hidden-state taps for DFlash/EAGLE3 drafters

[← patch registry](README.md) · [13 · Speculative decoding](../13-speculative-decoding.md)
Patch: [`0010-Aux-hidden-state-taps-for-DFlash-EAGLE3-drafters.patch`](../../patches/0010-Aux-hidden-state-taps-for-DFlash-EAGLE3-drafters.patch)
Files: [`vllm/model_executor/models/config.py`](../../src/vllm/model_executor/models/config.py), [`model.py`](../../src/vllm/models/qwen4_exp/nvidia/model.py) (~165 lines).

## What

Exposes **intermediate hidden states** ("taps") from selected decoder layers
so external drafters that consume multi-layer features (DFlash2, EAGLE-3) can
run on this model:

1. Selected layers' outputs are captured (with `_d3_hc_mean` helpers for the
   hyperconnection residual stack).
2. Taps ride the PP handoff as extra `IntermediateTensors` entries to the
   last rank, where the drafter lives.
3. `embed_tokens` is kept on the last PP rank for the drafter (the target
   built it on the first rank).
4. `speculative_config.method = "dflash"` is accepted (config guard updated;
   D3b comment: DFlash2 runs on the aux tap).

## Why

EAGLE-3-style drafters concatenate features from several layers, not just the
last — without taps they can't run on Qwen4-Exp at all. Under PP the taps
must survive the stage boundary; and the drafter needs embeddings that the
target only allocated on rank 0. (Asgard patches D3/D3b.)

## How

In [`model.py`](../../src/vllm/models/qwen4_exp/nvidia/model.py): tap
collection in the layer loop, `IntermediateTensors` population on non-last
ranks, embed-tensor retention logic on the last rank. The `_D3EagleModelMixin`
on `Qwen4ExpModel` is the drafter-facing interface.

## sm_80 relevance

Indirect — enables a second drafter family to be evaluated on the hardware;
extra tap tensors add PCIe traffic at the PP boundary (small: hidden-state
sized).

## Verification

DFlash2 drafter boot + acceptance metrics vs MTP baseline; PP=2 tap carriage
test (drafter on last rank receives taps).

## References

- Chapter: [13 · Speculative decoding §4](../13-speculative-decoding.md).
- [EAGLE-3 (arXiv:2406.16858)](https://arxiv.org/abs/2406.16858) — why multi-layer features.
