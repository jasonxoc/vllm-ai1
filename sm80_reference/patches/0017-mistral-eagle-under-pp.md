# Patch 0017 — Mistral Large 3 / Small 4 EAGLE under pipeline parallel

[← patch registry](README.md) · [13 · Speculative decoding](../13-speculative-decoding.md)
Patch: [`0017-Mistral-Large-3-Small-4-EAGLE-under-pipeline-paralle.patch`](../../patches/0017-Mistral-Large-3-Small-4-EAGLE-under-pipeline-paralle.patch)
Files: [`default_loader.py`](../../src/vllm/model_executor/model_loader/default_loader.py), [`deepseek_v2.py`](../../src/vllm/model_executor/models/deepseek_v2.py), [`mistral_large_3_eagle.py`](../../src/vllm/model_executor/models/mistral_large_3_eagle.py).

## What

`EagleMistralLarge3` asserted PP world size 1. Under PP the drafter runs on
the **last stage**, where four things broke; all four fixed:

1. **Input source**: `DeepseekV2Model.forward` takes its input from
   intermediate tensors on every rank but the first — so on the last rank the
   drafter must run its own layers there (honored via
   `has_own_embed_tokens = False` handling in `deepseek_v2.py`).
2. **Embedding**: the drafter checkpoint has no embedding and borrows the
   target's — which the target built only on the *first* stage. The drafter
   now declares `has_own_embed_tokens = False`, so
   `spec_decode_needs_target_embed` keeps a copy on the last stage and
   `maybe_share_target_embed` shares it.
3. **Layer numbering**: draft layers were numbered after *this stage's* layer
   count, reusing a target layer index on the last stage; now numbered after
   **all** layers.
4. **Loader filter confusion**: the drafter overwrites
   `vllm_config.model_config` with the draft config, so the
   [0003](0003-skip-other-pp-stage-weights.md) PP weight filter took the
   drafter for the target and applied `VLLM_PP_LAYER_PARTITION` (60 layers)
   to its 2 layers. The filter now takes the target from
   `speculative_config.target_model_config`.

PP=1 behavior unchanged.

## Why

Speculative decoding (EAGLE family) + PP must compose for Mistral L3/Small-4
serving on this 2-card build; the draft side had four independent PP bugs.

## How

See files; the commit message in the patch is the definitive walkthrough
(quoted in [13 §5](../13-speculative-decoding.md)).

## sm_80 relevance

Enables EAGLE spec decode across the PP pair on sm_80 hardware; no kernels.

## Verification

PP=2 boot with EAGLE config; acceptance metrics vs PP=1 baseline; loader logs
show drafter tensors loading on the last stage.

## References

- Chapter: [13 · Speculative decoding §5](../13-speculative-decoding.md) (diagram of the four fixes).
