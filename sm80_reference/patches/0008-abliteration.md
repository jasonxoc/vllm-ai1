# Patch 0008 — Runtime refusal abliteration (QWEN38_ABLITERATION)

[← patch registry](README.md) · [21 · Abliteration](../21-abliteration.md)
Patch: [`0008-Runtime-refusal-abliteration-QWEN38_ABLITERATION.patch`](../../patches/0008-Runtime-refusal-abliteration-QWEN38_ABLITERATION.patch)
Files: new [`abliteration.py`](../../src/vllm/models/qwen4_exp/nvidia/abliteration.py), plus wiring in [`model.py`](../../src/vllm/models/qwen4_exp/nvidia/model.py), [`mtp.py`](../../src/vllm/models/qwen4_exp/nvidia/mtp.py), [`ple_layer.py`](../../src/vllm/models/qwen4_exp/nvidia/ple_layer.py).

## What

`QWEN38_ABLITERATION=<name|path>` loads a unit "refusal direction" $r$
(JSON/safetensors, length `hidden_size`; bare names resolve under
`/srv/models/vllm/abliteration/`) and projects it out of **every
residual-stream writer**:

$$x \leftarrow x - r\,(r^\top x)$$

writers covered: attention `o_proj`, GDN `linear_attn.out_proj`, MoE block
output (routed + shared experts' `down_proj` sums), PLE `value_proj`, text
token embeddings, and the MTP embedding path. Weights on disk are untouched;
unset ⇒ zero cost.

## Why

Ported from DominikBucko/qwen38-flash-next-2x3090 (Apache-2.0); direction
recovered per Arditi et al. 2024 from the Apache-2.0
`orcarouter/Qwen3.8-Flash-Next-Uncensored` release. The runtime form equals
the static weight edit $W' = W - r(r^\top W)$ for one direction, so one
checkpoint serves both modes.

## How

`load_direction()` validates length + normalizes (fp32 CPU); each writer calls
`project(...)`. The multi-writer coverage is the subtle part — this model
writes to the residual stream from more places than a vanilla transformer
(hyperconnections, PLE, MTP), and missing one leaks the direction back in.

## sm_80 relevance

None (rank-1 elementwise work, negligible). Behavior feature.

## Verification

Direction file with wrong `hidden_size` raises; `=0`/unset loads nothing;
behavioral spot checks on refusal prompts vs baseline.

## References

- Chapter: [21 · Abliteration](../21-abliteration.md).
- [Refusal in LMs Is Mediated by a Single Direction (arXiv:2406.11717)](https://arxiv.org/abs/2406.11717).
