# 13 · Speculative decoding — MTP, n-gram lookup, EAGLE3/DFlash under PP

[← index](README.md) · prev: [12 · Attention & QSA](12-attention-and-qsa.md) · next: [14 · Scheduling](14-scheduling.md)

Speculative decoding is this build's throughput multiplier: on a
bandwidth-bound Ampere card, *verifying* 4 draft tokens costs nearly the
same as generating 1, so a good drafter converts idle bandwidth into tokens.
Five patches live here:
[p0009](patches/0009-w4a16-mtp-draft-head.md),
[p0010](patches/0010-aux-hidden-state-taps.md),
[p0011](patches/0011-mtp-ngram-lookup-frontend.md),
[p0012](patches/0012-spec-pad-mamba-splits-mixed-prefill.md) (scheduler side —
chapter [14](14-scheduling.md)), and
[p0017](patches/0017-mistral-eagle-under-pp.md).

---

## 1. The theory in one page

**Problem.** Decode generates 1 token/step and each step re-reads all weights
(§roofline in [03](03-sm80-ampere-ga100.md)). If you could *guess* the next
$k$ tokens cheaply and check all $k$ guesses in ONE forward pass (the target
model scores $k$ positions in parallel — prefill-style), accepted guesses are
free tokens.

**Mechanism.** A *drafter* proposes $\hat t_1..\hat t_k$ (plus the target's
top-1 continuation). The target runs one forward over
`[last_token, t̂₁…t̂_k]`, producing distributions at every position. Then
**speculative sampling**: accept the longest prefix where the draft token
matches a sample from the target's distribution (with the standard
rejection-sampling correction so the output distribution is *provably* the
target's — not an approximation):

$$P(\text{accept } \hat t) \propto \min\!\Big(1, \frac{P_{\text{target}}(\hat t)}{P_{\text{draft}}(\hat t)}\Big)$$

On rejection, resample from the corrected residual
$(P_{\text{target}} - P_{\text{draft}})_+ / \|\cdot\|_1$ and discard the rest.

> 📐 **Full math walkthrough:** [math_speculative_decoding.md](math_speculative_decoding.md) — the accept/reject rule with a worked 3-token table, the full proof that the output distribution equals the target's, and the geometric-series speedup formula with a tuning table.

```mermaid
sequenceDiagram
    participant D as drafter (cheap)
    participant T as target (full model)
    D->>D: propose t̂1..t̂4 (from hidden state / n-gram / own head)
    D->>T: verify batch: [x, t̂1, t̂2, t̂3, t̂4]
    T-->>D: distributions at all 5 positions
    Note over D: accept t̂1 ✓ t̂2 ✓ t̂3 ✗<br/>→ emit x, t̂1, t̂2, resample at pos 3<br/>discard t̂4
```

Expected speedup ≈ (accepted tokens per verify) / (1 + drafter overhead).
On this build the drafter is **the model's own MTP head** (trained for it), so
overhead is one small transformer block, and acceptance is high on
repetitive/agentic traffic.

> Deep dive: [Speculative decoding (Leviathan et al., arXiv:2211.17192)](https://arxiv.org/abs/2211.17192) ·
> [Speculative Sampling (Chen et al., arXiv:2302.01318)](https://arxiv.org/abs/2302.01318) — the two founding papers with the exact acceptance math ·
> [vLLM spec decode docs](https://docs.vllm.ai/en/latest/features/spec_decode/).

## 2. vLLM's spec-decode machinery

| Piece | File |
|---|---|
| Config (`speculative_config`, method, num_speculative_tokens…) | [`vllm/config/speculative.py`](../src/vllm/config/speculative.py) (patched by p0011) |
| Autoregressive drafter framework | [`vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py`](../src/vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py) (`AutoRegressiveSpeculator`) |
| MTP speculator | [`vllm/v1/worker/gpu/spec_decode/mtp/speculator.py`](../src/vllm/v1/worker/gpu/spec_decode/mtp/speculator.py) + [`mtp/config.py`](../src/vllm/v1/worker/gpu/spec_decode/mtp/config.py) (p0011) |
| n-gram lookup drafter (p0011) | [`vllm/v1/worker/gpu/spec_decode/ngram/lookup.py`](../src/vllm/v1/worker/gpu/spec_decode/ngram/lookup.py) — new file, 318 lines |
| EAGLE / DFlash / other drafters | [`vllm/v1/worker/gpu/spec_decode/eagle/`](../src/vllm/v1/worker/gpu/spec_decode/eagle/), [`dflash/`](../src/vllm/v1/worker/gpu/spec_decode/dflash/), [`dflash2/`](../src/vllm/v1/worker/gpu/spec_decode/dflash2/) |
| Rejection sampling on GPU | [`vllm/v1/sample/`](../src/vllm/v1/sample/) |

## 3. MTP — the model drafts for itself

The Qwen4-Exp checkpoint trains an **MTP head** alongside the model
([`mtp.py`](../src/vllm/models/qwen4_exp/nvidia/mtp.py):
`Qwen4ExpMultiTokenPredictor` — a small block taking the target's last hidden
state + an embedding, predicting the next-next token; iterated $k$ times to
draft $k$ tokens — DeepSeek-V3's design,
[arXiv:2412.19437](https://arxiv.org/abs/2412.19437) §1.5). Because the head
was trained *on the target's own hidden states*, acceptance rates are high
without any separate draft model.

### Patch 0009 — a quantized draft head

Default: the drafter shares the target's BF16 `lm_head` (big: vocab × hidden,
read every draft step). `VLLM_MTP_DRAFT_HEAD_PATH=/path/packed.gptq` makes
the drafter load **its own W4A16 Marlin lm_head** instead
([`mtp.py`](../src/vllm/models/qwen4_exp/nvidia/mtp.py) — `_QuantDraftHeadConfig`,
`_remap_*` helpers; drafter-side wiring in
[`spec_decode/eagle/utils.py`](../src/vllm/v1/worker/gpu/spec_decode/eagle/utils.py)).
4× less bandwidth per draft step, and the draft head no longer needs BF16
VRAM. The Marlin kernel side is [06](06-marlin-and-repack.md).

### Patch 0011 — n-gram lookup front-end

The cheapest possible drafter: **copying**. If the request's own recent
context contains an earlier occurrence of its current suffix, the tokens that
*followed* that occurrence are an excellent guess (agents echoing tool output,
code editing, quoting). Patch 0011 (a backport of upstream #60615's idea)
adds `speculative_config.ngram_lookup`:

- New GPU kernel/driver: [`NgramLookup`](../src/vllm/v1/worker/gpu/spec_decode/ngram/lookup.py)
  — batched Triton scan: for each request find the longest suffix of length
  in `[min_n, max_n]` (default window 12–16) occurring earlier (rightmost
  wins), gather the `num_tokens` following tokens.
- Policy in [`mtp/speculator.py`](../src/vllm/v1/worker/gpu/spec_decode/mtp/speculator.py):
  **one running request** + n-gram match → draft by copy, *skip MTP entirely*;
  otherwise draft with MTP. Single-request focus matters: this build serves
  low-concurrency interactive agents where n-gram hits are frequent and the
  MTP overhead isn't worth paying.
- Config surface: [`vllm/config/speculative.py`](../src/vllm/config/speculative.py).

## 4. Patch 0010 — taps for external drafters (DFlash/EAGLE3)

Some drafter families need *intermediate* hidden states, not just the last
one (EAGLE-3 concatenates multi-layer features,
[arXiv:2406.16858](https://arxiv.org/abs/2406.16858)). Patch
[p0010](patches/0010-aux-hidden-state-taps.md) adds, in
[`model.py`](../src/vllm/models/qwen4_exp/nvidia/model.py):

1. **Aux taps**: selected layers' outputs are exposed (`_d3_hc_mean` and
   friends) as additional `IntermediateTensors` entries.
2. **PP carriage**: taps ride the pipeline handoff to the last rank where the
   drafter lives; `embed_tokens` is kept on the last PP rank for the drafter
   (the drafter needs embeddings but runs after the target's slabs).
3. **Method registration**: `speculative_config.method = "dflash"` accepted
   (config guard in [`vllm/model_executor/models/config.py`](../src/vllm/model_executor/models/config.py));
   DFlash2 runs on these taps.

## 5. Patch 0017 — EAGLE under pipeline parallel (Mistral models)

The four fixes, from the patch's own commit message (worth reading whole —
it's the best mini-tutorial on how PP interacts with drafters):

```mermaid
flowchart TD
    pp2["target runs PP=2;<br/>drafter runs on last stage"] --> f1["1. DeepseekV2Model.forward takes input<br/>from intermediate tensors on every rank<br/>but the first → drafter must run layers itself"]
    pp2 --> f2["2. drafter checkpoint has NO embedding;<br/>borrows target's — which was built on<br/>stage 0 only → has_own_embed_tokens=False<br/>keeps a copy on the last stage"]
    pp2 --> f3["3. draft layers numbered after THIS<br/>stage's layer count → collides with a target<br/>layer index → number after ALL layers"]
    pp2 --> f4["4. drafter overwrites model_config with the<br/>draft config → p0003's PP filter applied the<br/>60-layer partition to the 2-layer drafter →<br/>take target from speculative_config.target_model_config"]
```

Files: [`mistral_large_3_eagle.py`](../src/vllm/model_executor/models/mistral_large_3_eagle.py),
[`deepseek_v2.py`](../src/vllm/model_executor/models/deepseek_v2.py),
[`default_loader.py`](../src/vllm/model_executor/model_loader/default_loader.py).
PP=1 behavior unchanged.

## 6. Scheduler-side interactions (patch 0012)

Spec drafts change batch shapes every step (acceptance varies), which fights
CUDA graphs and hybrid state. Patch
[p0012](patches/0012-spec-pad-mamba-splits-mixed-prefill.md) adds
`VLLM_SPEC_PAD_NEW_REQS` (pad new-request rows so graph capture sizes stay
stable) — detailed in [14 · Scheduling](14-scheduling.md).

## 7. Enabling & tuning

Serve-env shape (see [`recipe/serve/awq-pp2.env`](../recipe/serve/awq-pp2.env)):

```json
"speculative_config": {
  "method": "mtp",
  "num_speculative_tokens": 3,
  "ngram_lookup": {"min_n": 12, "max_n": 16, "num_tokens": 4}
}
```

Tuning intuition:

- More draft tokens → wider verify GEMM (better bandwidth use) but lower joint
  acceptance ($\prod$ of per-step acceptance) and more wasted work on reject.
  Sweet spots are typically 2–5 for MTP heads.
- Watch the acceptance-rate metrics vLLM exposes
  ([spec decode metrics](../src/vllm/v1/spec_decode/metrics.py)) — if
  acceptance < ~0.6 the drafter is costing more than it earns; consider
  disabling n-gram or trimming draft length.

### Web references

- [Speculative decoding (arXiv:2211.17192)](https://arxiv.org/abs/2211.17192) · [Speculative sampling (arXiv:2302.01318)](https://arxiv.org/abs/2302.01318).
- [EAGLE (arXiv:2401.15077)](https://arxiv.org/abs/2401.15077) · [EAGLE-3 (arXiv:2406.16858)](https://arxiv.org/abs/2406.16858) — feature-level drafting; the family p0010's taps serve.
- [DeepSeek-V3 technical report (arXiv:2412.19437)](https://arxiv.org/abs/2412.19437) — MTP training objective and inference use.
- [Medusa (arXiv:2401.10774)](https://arxiv.org/abs/2401.10774) — the multi-head alternative, for contrast.
- [vLLM: how speculation is verified](https://docs.vllm.ai/en/latest/design/spec_decode/) (design doc, upstream).
- Upstream PR [#60615](https://github.com/vllm-project/vllm/pull/60615) — the n-gram front-end p0011 backports.
