# Patch 0011 — MTP n-gram lookup front-end (backport of #60615)

[← patch registry](README.md) · [13 · Speculative decoding](../13-speculative-decoding.md)
Patch: [`0011-MTP-n-gram-lookup-front-end-backport-of-60615.patch`](../../patches/0011-MTP-n-gram-lookup-front-end-backport-of-60615.patch) (~520 lines, new file `ngram/lookup.py` 318 lines)
Files: [`vllm/config/speculative.py`](../../src/vllm/config/speculative.py), [`autoregressive/speculator.py`](../../src/vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py), [`mtp/config.py`](../../src/vllm/v1/worker/gpu/spec_decode/mtp/config.py), [`mtp/speculator.py`](../../src/vllm/v1/worker/gpu/spec_decode/mtp/speculator.py), new [`ngram/lookup.py`](../../src/vllm/v1/worker/gpu/spec_decode/ngram/lookup.py), `target_dependent_ar/speculator.py`.

## What

`speculative_config.ngram_lookup: true` — with `method='mtp'` and **exactly
one running request**, draft by *copying*: find the longest suffix of length
in `[prompt_lookup_min, prompt_lookup_max]` (default **12–16**) occurring
earlier in the request's own context (rightmost wins) and take the tokens
that followed it; **skip the MTP decode steps entirely** on a hit. No match
(or >1 request) ⇒ draft with MTP as usual.

## Why

Agent/code traffic is copy-heavy: the model often literally repeats earlier
context. A copied draft costs ~nothing (no MTP forward) and acceptance is high
when it hits. Window 12–16 chosen as best-of-{5, 8, 12–16} on SPEED-Bench,
Blazedit and a copy-heavy probe (upstream #60615's measurement) — longer
matches replace fewer *good* MTP drafts with wrong copies.

## How

- [`NgramLookup`](../../src/vllm/v1/worker/gpu/spec_decode/ngram/lookup.py):
  batched Triton scan over the request token history (block sizes chosen by
  context length; per-request scratch; returns `[num_reqs, num_tokens]`
  drafts + `has_match`). Non-matching requests get their last sampled token
  repeated and `has_match=False`.
- Config: `ngram_lookup` field + window defaults preserved across
  `config_cls.configure(self)` resets (`_resolve_prompt_lookup_window`).
- Policy in `mtp/speculator.py`: single-request + match ⇒ copy-draft;
  otherwise MTP.

## sm_80 relevance

Pure win on bandwidth-bound hardware: a copy-draft step consumes no extra
model forward at all; the verify GEMM is the same width MTP would use.

## Verification

Unit behavior of `NgramLookup` (match/no-match/partial); acceptance-rate
metrics on copy-heavy vs creative prompts; single-request gating (concurrency
>1 must fall back to MTP).

## References

- Chapter: [13 · Speculative decoding §3](../13-speculative-decoding.md).
- Upstream [PR #60615](https://github.com/vllm-project/vllm/pull/60615) — the design being backported.
