# 📐 KV-cache quantization — per-token-head scales, and the exactness of "scale after the dot"

Source chapters: [11 · KV cache & caching](11-kv-cache-and-caching.md) · [12 · Attention & QSA](12-attention-and-qsa.md)
Prerequisites: [math_quantization_affine](math_quantization_affine.md) (rounding & scales) · [math_attention_and_generation](math_attention_and_generation.md) (what K/V are)

Patch [0007](patches/0007-int8-fp8-kv-cache-qsa.md) stores attention keys and
values as INT8 (or FP8-as-storage) with one FP32 scale per *(token, head)*.
This file explains each design decision with arithmetic — including the small
algebraic fact that makes applying the scale *after* the dot product exact.

---

## 1. What's being shrunk

For one layer, the cache holds, per past token $t$ and per KV head $h$, two
vectors of length $d_{head}$ (the key $\mathbf{k}_{t,h}$ and value
$\mathbf{v}_{t,h}$). In BF16 that's 2 bytes each. Over a 262 144-token
context the cache is the second-biggest thing decode reads — so halving its
bytes nearly halves the memory traffic of attention.

---

## 2. The quantizer (same ruler as weights)

For each vector, pick a scale $s$ = "how big is one integer step", chosen so
the vector's largest entry maps to the largest integer (127 for INT8):

$$s_{t,h} = \frac{\max_i |k_{t,h,i}|}{127}, \qquad
k^{q}_{t,h,i} = \mathrm{round}\!\left(\frac{k_{t,h,i}}{s_{t,h}}\right) \in [-127, 127]$$

Decompression: $\hat k = s_{t,h}\, k^{q}$, with error at most $s_{t,h}/2$ per
entry (the half-step bound from
[math_quantization_affine §2](math_quantization_affine.md#2-the-ruler-analogy-uniform-affine-quantization)).

### Why per *token* and per *head*?

The scale adapts to **how loud this vector is**:

- **Per tensor** (one scale for the whole cache): one loud token — say an
  "attention sink" (the first tokens of a prompt, which every later token
  partially attends to, and which notoriously hold huge values) — forces a
  huge global step size, and every quiet token gets crushed to a handful of
  integers. Terrible accuracy.
- **Per token** (one scale for all heads of one token): fixes the loud-token
  problem.
- **Per token *and* head**: some heads are systematically louder than others
  (measured, model-dependent). Paying one FP32 (4-byte) scale per head per
  token captures that too.

### The cost arithmetic

Per token per layer, with $n_{kv}$ heads and head dim $d$:

| scheme | bytes | note |
|---|---|---|
| BF16 K+V | $4\, n_{kv}\, d$ | baseline |
| INT8 K+V + FP32 scales | $2\, n_{kv}\, d + 8\, n_{kv}$ | scales add $8 n_{kv}$ bytes |

With $d = 128$: scales are $8/256 = 3.1\%$ overhead — you keep ~48% of the
savings. (For $d = 128$, per-token overhead is 8 bytes against 512 bytes of
data.) This build measures KV capacity going **744 k → 1.35 M tokens** at the
same VRAM budget (recipe benchmarks).

---

## 3. The exactness trick: scale *after* the dot product

The kernel never decompresses. Attention needs
$\mathbf{q}\cdot\mathbf{k}$ (a dot product) and $\sum_t p_t \mathbf{v}_t$ (a
weighted sum). Notice what happens if you use the *quantized* vectors and
apply the scale outside:

$$\mathbf{q}\cdot \hat{\mathbf{k}} \;=\; \mathbf{q}\cdot\big(s\,\mathbf{k}^{q}\big) \;=\; s\,(\mathbf{q}\cdot\mathbf{k}^{q})$$

**Why is that legal?** Because the dot product is *linear in each argument*:
pulling a constant out of one side just pulls it out of the result —
$(2\cdot3) + (2\cdot4) = 2\,(3+4)$. That's grade-school factoring, wearing a
linear-algebra costume. The catch: it's exact **only if $s$ is constant
across the whole dot product** — i.e. constant across the head dimension.
That's exactly the guarantee "per (token, head)" granularity provides. A
*per-channel* scheme (a different scale for each of the $d$ entries) could
**not** be pulled out and would require decompression inside the kernel.

So the kernel computes:

$$\mathrm{score}_t = \big(\mathbf{q}\cdot \mathbf{k}^{q}_t\big)\cdot s^{K}_t, \qquad
\mathbf{o} = \sum_t p_t\, \mathbf{v}^{q}_t \cdot s^{V}_t$$

— integer-ish dots at full speed, one multiply by the token's scale on the
way out. The INT8→BF16 widening the kernel does is *exact* (every INT8 value
is representable in BF16), so the only error is the original rounding.

> 🎥 **Visual:** [Khan Academy: properties of operations / distributive property](https://www.khanacademy.org/math/arithmetic/home-math/home-math-review/v/properties-of-addition-and-multiplication) — the factoring step above;
> for the attention side: [math_attention_and_generation §3](math_attention_and_generation.md#3-attention-step-by-step).

---

## 4. Why the scales live *outside* the KV pages

The scale cache is a separate tensor because the KV pages are managed as
opaque fixed-size blocks ([PagedAttention](11-kv-cache-and-caching.md#1-why-the-kv-cache-exists)),
shared between requests via copy-on-write. Two consequences patch 0007 had to
handle:

1. **Allocation**: scales need their own pool, indexed the same way as KV
   blocks (the patch adds `stride_s_block/token/head` to the kernel so it can
   find them).
2. **Copy-on-write consistency** (the patch's "K1" fix): if request B shares
   request A's block and then diverges, the block is *cloned* — and the clone
   must carry its scales. Forgetting that would have B reading A's scales:
   silently wrong outputs. Any side table of a CoW-managed cache inherits the
   CoW obligations.

---

## 5. INT8 vs FP8 on sm_80, one paragraph

Both store one byte per value and get identical capacity. The difference is
*arithmetic support*: Ampere (sm_80) has native INT8 machinery but **no FP8
tensor cores**, so FP8 keys must be *widened* to BF16 before any math
(the widening itself is exact — FP8's 8 bits fit inside BF16's 8-bit mantissa
+ wider exponent). INT8 is therefore the recommended dtype on this hardware;
FP8 buys the same bytes with different rounding behavior (floating point:
bigger values get proportionally bigger steps — sometimes better for
heavy-tailed distributions, sometimes worse; it's an empirical choice, and
here it's offered mainly for checkpoint compatibility).
See [03 · sm_80](03-sm80-ampere-ga100.md) for the hardware table.

> 📚 [KVQuant (arXiv:2401.18079)](https://arxiv.org/abs/2401.18079) — per-channel/per-token KV quantization research;
> [FP8 Formats for Deep Learning (arXiv:2310.10537)](https://arxiv.org/abs/2310.10537) — the E4M3/E5M2 formats in one paper.
