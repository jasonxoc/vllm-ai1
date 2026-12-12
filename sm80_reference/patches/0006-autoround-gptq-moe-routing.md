# Patch 0006 — AutoRound/GPTQ MoE routing fixes

[← patch registry](README.md) · [05 · Quantization](../05-quantization-fundamentals.md)
Patch: [`0006-AutoRound-GPTQ-MoE-routing-fixes.patch`](../../patches/0006-AutoRound-GPTQ-MoE-routing-fixes.patch)
Files: [`inc/config_parser.py`](../../src/vllm/model_executor/layers/quantization/inc/config_parser.py), [`moe_wna16.py`](../../src/vllm/model_executor/layers/quantization/moe_wna16.py), [`common/ngram_embedding.py`](../../src/vllm/models/qwen4_exp/common/ngram_embedding.py), [`mtp.py`](../../src/vllm/models/qwen4_exp/nvidia/mtp.py), tests ×2.

## What

Four correctness fixes for quantized MoE on this checkpoint family:

1. **`moe_wna16` reads `modules_to_not_convert`** from `config.json` — the
   router gate is no longer quantized.
2. **INC config resolves per-expert `extra_config` entries** for
   `RoutedExperts`, ignoring siblings such as the router gate (an entry meant
   for experts was matching *everything* in the block).
3. **MTP draft remaps `extra_config` layer ids** — the drafter renumbers
   layers; without remapping, quantization rules apply to the wrong layers.
4. **PLE stays unquantized under MoeWNA16** — guards in
   `common/ngram_embedding.py`.

## Why

A quantized router gate scrambles expert selection (the gate's logits are the
*most* sensitive tensor in an MoE — top-k over near-ties), and misapplied
`extra_config` silently changes which layers get which format. Symptom class:
garbage generations that still "look" like the model.

## How

Config-parser changes in
[`inc/config_parser.py`](../../src/vllm/model_executor/layers/quantization/inc/config_parser.py)
(resolve entries by module class *and* expert membership); skip-list honoring
in [`moe_wna16.py`](../../src/vllm/model_executor/layers/quantization/moe_wna16.py);
id remap in [`mtp.py`](../../src/vllm/models/qwen4_exp/nvidia/mtp.py)
(`_remap_quantized_layers` / `_remap_ignored_layers` territory).

Tests: `tests/models/qwen4_exp/test_config.py` (MTP override sets draft
config), `tests/quantization/test_auto_round.py`.

## sm_80 relevance

None hardware-specific — but this is *the* checkpoint family (AutoRound 3 bpw)
that makes the model fit and run fast on sm_80 at all
([05](../05-quantization-fundamentals.md)).

## Verification

The two test files above; plus generation smoke tests comparing gate logits
BF16-vs-quantized on calibration prompts (the recipe's sanity pattern).

## References

- [AutoRound](https://arxiv.org/abs/2309.05516) · [Intel Neural Compressor](https://github.com/intel/neural-compressor).
- Chapter: [05 · Quantization §5–6](../05-quantization-fundamentals.md).
