# Patch 0016 — [Model] NemotronH VL: pipeline parallel (SupportsPP)

[← patch registry](README.md) · [07 · Pipeline parallelism](../07-pipeline-parallelism.md)
Patch: [`0016-Model-NemotronH-VL-pipeline-parallel-SupportsPP.patch`](../../patches/0016-Model-NemotronH-VL-pipeline-parallel-SupportsPP.patch)
Files: [`ep_weight_filter.py`](../../src/vllm/model_executor/model_loader/ep_weight_filter.py), [`nano_nemotron_vl.py`](../../src/vllm/model_executor/models/nano_nemotron_vl.py).

## What

Makes `NemotronH_Nano_VL_V2` (vision-language) run under pipeline parallel:

1. Declares `SupportsPP`; builds empty `IntermediateTensors` from the
   **language model** (the handoff is text-hidden-states only).
2. **Multimodal weights load on the first PP stage only** — the vision tower
   lives on rank 0; rank 1 never reads it.
3. `ep_weight_filter` treats **nested `mtp.*` tensors** as MTP (not
   expert-parallel), so the [0003](0003-skip-other-pp-stage-weights.md) filter
   and MTP-stage rules apply to them.

## Why

Same pattern as the Qwen4-Exp PP work: PP is easy for the text stack and
hard for everything around it (vision towers, MTP heads). Without this, the
VL model can't use both CMP 170HX cards.

## How

`make_empty_intermediate_tensors` delegation + stage-gated weight loading in
[`nano_nemotron_vl.py`](../../src/vllm/model_executor/models/nano_nemotron_vl.py);
name-pattern rule in [`ep_weight_filter.py`](../../src/vllm/model_executor/model_loader/ep_weight_filter.py).

## sm_80 relevance

Enables the 2-card layout for this model family; no kernels touched.

## Verification

PP=2 boot + image-input smoke test; per-rank load logs show vision weights
only on rank 0.

## References

- Chapter: [07 · PP §6](../07-pipeline-parallelism.md).
- [Nemotron-H / Nemotron-VL model family](https://huggingface.co/nvidia) — upstream model docs.
