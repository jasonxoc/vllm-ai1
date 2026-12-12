# 05 · Quantization fundamentals — GPTQ, AWQ, AutoRound, and the math

[← index](README.md) · prev: [04 · Model loading](04-model-loading.md) · next: [06 · Marlin & weight repack](06-marlin-and-repack.md)

The checkpoint this build serves is **INT4 (≈3 bpw) group-quantized**
(GPTQ-format weights, quantized with AutoRound), with an MoE whose routing
needed patching ([p0006](patches/0006-autoround-gptq-moe-routing.md)) and an
optional FP8 MoE variant whose Marlin repack needed patching
([p0020](patches/0020-fp8-moe-marlin-compiled-repack.md)). This chapter is
the math and the vocabulary; [06](06-marlin-and-repack.md) covers the runtime
kernels.

---

## 1. Why quantize at all (recap of the roofline)

From [03](03-sm80-ampere-ga100.md): decode is memory-bandwidth-bound, and the
bytes moved per token ≈ the size of the weights touched. BF16 = 2 bytes per
weight. INT4 = 0.5 bytes. If the GPU can't compute faster than it reads,
**4-bit weights ≈ 4× more tokens/second**, at some accuracy cost. Quantization
is therefore not an "accuracy hack" on this build — it is the *primary
throughput mechanism*, and the reason Marlin (a kernel that reads 4-bit and
computes in 16-bit) matters so much.

## 2. Uniform affine quantization — the base primitive

Almost every LLM quantizer (GPTQ, AWQ, bitsandbytes, AutoRound…) is a
**uniform affine** map from a float tensor $W$ to integers plus per-group
scales. Split each weight row into groups of $g$ values (GPTQ default
`groupsize=128`; smaller groups = more accuracy, more scale storage):

$$q = \mathrm{clamp}\!\left(\left\lfloor \frac{w}{\Delta} + Z \right\rceil,\ 0,\ 2^b - 1\right),
\qquad
\Delta = \frac{\max(w_g) - \min(w_g)}{2^b - 1},\quad
Z = \mathrm{round}(-\min(w_g)/\Delta)$$

Decompression:

$$\hat w = \Delta\,(q - Z)$$

- $b=4$: 16 levels, $\Delta$ and $Z$ stored per group as FP16 →
  overhead $= 2\cdot 2/g$ bytes/weight; at $g=128$ that's ~0.03 bpw on top of
  4 → the "3 bpw" checkpoints ([iiusi0n](../iiusi0n/README.md)) include the
  MTP head in BF16 etc.
- **Symmetric vs asymmetric**: $Z=0$ (symmetric) is cheaper to dequantize in
  a kernel; GPTQ/AutoRound checkpoints usually store zeros anyway.
- **Packing**: four 4-bit values live in one `int32` (`qweight`), which is why
  every tensor name ends in `qweight`, `qzeros`, `scales`, `gptq_act_order`,
  `gptq_group_size`.

> Deep dive: [Dettmers, "LL.int8()"](https://arxiv.org/abs/2208.07339) ·
> [Hugging Face quantization overview](https://huggingface.co/docs/transformers/main/en/quantization/overview)
> and [Frantar's GPTQ-v2 explainer](https://frantar.me/blog/gptq-v2/) — the cleanest derivation of the update rule above.

> 📐 **Full math walkthrough:** [math_quantization_affine.md](math_quantization_affine.md) — the ruler analogy with a worked 5-weight table, the half-step error bound, group/bpw arithmetic, bit packing, and AWQ's scaling trick in one paragraph of algebra.

## 3. GPTQ — quantizing with a Hessian

Naive round-to-nearest per weight ignores that *later* weights can compensate
for *earlier* quantization error. GPTQ (Frantar & Alistarh,
[arXiv:2210.17323](https://arxiv.org/abs/2210.17323)) quantizes column by
column and spreads each column's error onto the not-yet-quantized columns,
using the layer's (calibration-data) Hessian

$$H = 2 X^\top X, \qquad X \in \mathbb{R}^{n_{tok} \times d_{in}}$$

to measure which output directions are sensitive. The key identity: after
quantizing column $q$, the exact error compensation for all remaining columns
is an **OBQ-style update**

$$W_{:,j} \leftarrow W_{:,j} - \frac{(w_{:,q} - \hat w_{:,q})}{[H^{-1}]_{qq}}\,[H^{-1}]_{q,\,j:(j+g)}$$

and GPTQ's two engineering contributions are (a) doing the Cholesky-based
$H^{-1}$ updates *lazily in blocks* (Cholesky–OBQ, so the whole layer needs
one pass) and (b) **act-order** — permuting columns by descending activation
magnitude first, which measurably reduces outlier damage (this is the
`gptq_act_order`/`desc_act` flag in checkpoints, and why kernels must know
about it — Marlin has act-order variants).

Error bound intuition: the objective GPTQ minimizes layer-wise is

$$\|W X - \hat W X\|_2^2 = \mathrm{tr}\!\left((W-\hat W) H (W-\hat W)^\top\right)$$

i.e. error weighted by *what the data actually does to the layer*, not raw
weight-space distance.

> 📐 **Full math walkthrough:** [math_gptq_hessian.md](math_gptq_hessian.md) — derivatives from zero, the full $H = 2X^\top X$ derivation (it's just expanding a square), the OBQ compensation term read piece by piece, and a 3-dimensional toy example.

## 4. AWQ — activation-aware weight scaling

AWQ (Lin et al., [arXiv:2306.00978](https://arxiv.org/abs/2306.00978))
observes ~1% of *channels* carry huge activations ("outliers"); quantizing
their weights is catastrophic. Instead of mixed precision, AWQ finds per-input-channel
scales $s_i$ and *rescales* the math: multiply weights in column $i$ by $s_i$
and divide the preceding activation by $s_i$ (mathematically identity in
BF16, but it shrinks the outlier weights into the representable range). The
$s$ are grid-searched to minimize output error. AWQ is **W4A16**: weights
INT4, activations stay 16-bit.

On this build: "AWQ-INT4" in the checkpoint name refers to this family; the
runtime path is the GPTQ-format loader + Marlin W4A16 kernel (the formats are
interchangeable at kernel level since both are group-affine INT4). The
[auto_awq.py](../src/vllm/model_executor/layers/quantization/auto_awq.py)
config handles AWQ-packed GPTQ checkpoints.

## 5. AutoRound — sign-gradient quantization

**AutoRound** (Intel, [arXiv:2309.05516](https://arxiv.org/abs/2309.05516),
[code](https://github.com/IntelPython/auto_round)) simulates quantization
during a few hundred steps of training and optimizes each weight's rounding
decision by sign-gradient descent on the *task loss* (not a proxy like the
Hessian): round $w$ up or down to minimize $\|\,f(\hat W) - f(W)\,$ on
calibration batches, with learnable per-group scale/offset. It produces
GPTQ-format checkpoints (so it loads through the same GPTQ code path) and is
how the main and "Uncensored" 3 bpw checkpoints here were made
([iiusi0n/README.md](../iiusi0n/README.md): "quantized by AutoRound in the
main checkpoint").

### Patch 0006 — where AutoRound meets MoE routing

`config.json` for MoE models often lists `modules_to_not_convert` (layers to
keep in BF16 — here the router gate and the PLE, which must not be
quantized). Three bugs were fixed in
[p0006](patches/0006-autoround-gptq-moe-routing.md):

1. [`moe_wna16.py`](../src/vllm/model_executor/layers/quantization/moe_wna16.py)
   ignored `modules_to_not_convert` → the **router gate got quantized**,
   scrambling expert selection.
2. The INC (Intel Neural Compressor) config parser resolved
   `extra_config` entries *per module class*, so a `RoutedExperts` entry
   wrongly applied to siblings (the gate). Now entries resolve per-expert.
3. The MTP draft head renumbers layers; `extra_config` layer ids must be
   remapped or the draft loads BF16 where it should be quantized (and
   vice-versa).

```mermaid
flowchart TD
    cfgjson["config.json:<br/>quantization_config:<br/>  modules_to_not_convert: [gate, PLE, ...]<br/>  extra_config: {RoutedExperts: ...}"]
    cfgjson --> p["patch 0006 parser"]
    p --> gate["router gate → BF16 (not converted)"]
    p --> experts["per-expert weights → INT4 via INC entries"]
    p --> ple["PLE table → stays BF16-on-NVMe (unquantized)"]
    p --> mtp["MTP layers → extra_config ids remapped"]
```

> Deep dive: [AutoRound GitHub](https://github.com/IntelPython/auto_round) ·
> [Intel: "AutoRound: the best free lunch for LLM quantization"](https://intel.ai/studio/blogs/autoround-the-best-free-lunch-for-llm-compression-and-quantization/)

## 6. MoE quantization formats: WNA16 and friends

Mixture-of-Experts layers are many small GEMMs (one per expert). vLLM's
[`moe_wna16.py`](../src/vllm/model_executor/layers/quantization/moe_wna16.py)
implements GPTQ/AWQ-style **W4A16/W8A16 fused-expert GEMM**: all experts'
weights are stacked, the router picks top-$k$, and a masked GEMM computes
only selected experts. On sm_80 there's no FP8 MoE hardware, so an FP8 MoE
checkpoint instead runs **Marlin FP8** (weights stored FP8, dequantized to
BF16 inside the Marlin kernel) — repacked with the compiled path by
[p0020](patches/0020-fp8-moe-marlin-compiled-repack.md) because the CPU
fallback took ~3.5 minutes per load.

## 7. KV-cache quantization

Separate from weights: the [KV cache](11-kv-cache-and-caching.md) can be
stored INT8 (or FP8-as-storage) with **per-token, per-head** scales
([p0007](patches/0007-int8-fp8-kv-cache-qsa.md)):

$$k^{quant}_{t,h} = \mathrm{round}(k_{t,h} / s_{t,h}), \qquad s_{t,h} = \max|k_{t,h}| / 127$$

Per-token-head granularity matters because attention-sink channels have
wildly different magnitudes per position; a single global scale destroys
accuracy. The scales themselves live in FP32 caches *outside* the KV pages
(quant: $[T, n_{kv}, 2]$ floats per layer ≈ 1/64 of the savings if KV were
BF16 INT4 — still hugely net-positive vs BF16 KV).

> 📐 **Full math walkthrough:** [math_kv_quantization.md](math_kv_quantization.md) — scale selection arithmetic, why per-token-head granularity, the overhead table, and the exactness proof for applying scales after the dot product.

### Web references

- [GPTQ paper (arXiv:2210.17323)](https://arxiv.org/abs/2210.17323) and [GPTQ repo](https://github.com/IST-DASLab/gptq) — the canonical implementation.
- [AWQ paper (arXiv:2306.00978)](https://arxiv.org/abs/2306.00978) · [AWQ repo](https://github.com/casper-hansen/AutoAWQ).
- [AutoRound paper (arXiv:2309.05516)](https://arxiv.org/abs/2309.05516) · [repo](https://github.com/IntelPython/auto_round).
- [OBQ: Optimal Brain Quantization (arXiv:2206.11880)](https://arxiv.org/abs/2206.11880) — GPTQ's exact-update predecessor; and [Frantar's GPTQ-v2 blog](https://frantar.me/blog/gptq-v2/) for the cleanest derivation. Full walkthrough: [math_gptq_hessian.md](math_gptq_hessian.md).
- [vLLM quantization support matrix](https://docs.vllm.ai/en/latest/features/quantization/index.html) — which formats vLLM runs on which GPUs (note: FP8 needs Ada+; that's why sm_80 uses these paths).
- [Kwon et al. (PagedAttention/vLLM paper, arXiv:2309.06180)](https://arxiv.org/abs/2309.06180) §4 for KV quantization context.
