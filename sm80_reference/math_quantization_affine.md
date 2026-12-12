# 📐 Quantization math — rounding reals to 4 bits (plus AWQ's scaling trick)

Source chapter: [05 · Quantization fundamentals](05-quantization-fundamentals.md)
Companions: [math_gptq_hessian](math_gptq_hessian.md) · [math_kv_quantization](math_kv_quantization.md) · [math_roofline](math_roofline.md)

Quantization = trading a little precision for a lot of bytes. This file builds
the entire scheme — scale, zero point, groups, rounding error, bits-per-weight
arithmetic — from middle-school arithmetic. Everything here is the
foundation for GPTQ ([next file](math_gptq_hessian.md)) and KV-cache
quantization ([math_kv_quantization](math_kv_quantization.md)).

---

## 1. The problem, in bytes

A BF16 number costs 2 bytes. An INT4 number costs 0.5 bytes (it's stored
packed 8-per-64-bit-word). If decode speed is set by *bytes read per second*
([math_roofline](math_roofline.md)), then in the ideal case INT4 weights make
generation **4× faster**. The question is only: how much does the model break?

Quantization answers by representing each weight with a *small integer* plus
shared bookkeeping.

---

## 2. The ruler analogy (uniform affine quantization)

Imagine the group of weights in some layer spans from $-0.8$ to $+1.2$. You
have 16 marks on a ruler ($2^4 = 16$ levels for 4 bits: integers 0…15). Lay
the ruler across the range so each mark covers an equal slice:

$$\Delta = \frac{\max(w_g) - \min(w_g)}{2^b - 1} \qquad \text{("the step size")}$$

With the example: $\Delta = (1.2 - (-0.8))/15 = 0.133\overline{3}$.

Now every weight becomes *which mark is it nearest to*:

$$q = \mathrm{round}\!\left(\frac{w}{\Delta} + Z\right) \quad\text{clamped to } [0,\ 2^b - 1]$$

The $Z$ ("zero point") slides the ruler so that the integer $0$ lands on the
group's minimum instead of on zero itself:

$$Z = \mathrm{round}\!\left(-\frac{\min(w_g)}{\Delta}\right)$$

**Why bother with $Z$?** If the group's weights are all positive (say
$0.5\dots1.2$) and you insisted integer 0 = weight 0, you'd waste half your
16 marks below the minimum. Sliding the ruler so 0 sits at the min uses all
16 marks on the actual data. (When $Z = 0$ the scheme is called *symmetric* —
common when weights are centered at zero anyway.)

**Decompression** is the ruler read backwards:

$$\hat w = \Delta\,(q - Z)$$

### Worked example

Group of 5 weights, min $-0.4$, max $0.8$, 4-bit ($2^4-1 = 15$ levels):

- $\Delta = (0.8-(-0.4))/15 = 0.08$
- $Z = \mathrm{round}(0.4/0.08) = 5$

| weight $w$ | $w/\Delta + Z$ | rounded $q$ | $\hat w = 0.08(q-5)$ | error |
|---|---|---|---|---|
| $-0.40$ | 0.0 | 0 | $-0.40$ | 0.000 |
| $-0.13$ | 3.375 | 3 | $-0.16$ | −0.03 |
| $0.05$ | 5.625 | 6 | $0.08$ | +0.03 |
| $0.42$ | 10.25 | 10 | $0.40$ | −0.02 |
| $0.80$ | 15.0 | 15 | $0.80$ | 0.000 |

Every error is at most $\Delta/2 = 0.04$ — that's the **fundamental
guarantee**: *rounding to the nearest mark errs by at most half a step.*
Everything smarter (GPTQ, AutoRound) is about *choosing the marks well*,
never about beating this bound per-weight.

> 🎥 **Visual:** type `round(x/0.08)` into [Desmos](https://www.desmos.com/calculator) and overlay $y=x$: you'll see the staircase — flat steps (the quantized value) against the diagonal (the truth), with the sawtooth error between them zooming in as `x - 0.08*round(x/0.08)`.
> 📚 [Hugging Face quantization overview](https://huggingface.co/docs/transformers/main/en/quantization/overview) — the vocabulary (asymmetric/symmetric, per-channel, …) in one page.

---

## 3. Groups: shrinking the ruler

The ruler's step $\Delta$ is set by the group's **range**. One weight far from
zero (an *outlier*) stretches the ruler and makes every other mark coarser.
Fix: quantize in **groups** of $g$ weights (GPTQ default $g = 128$), each with
its own $\Delta$ and $Z$ stored alongside.

- Smaller $g$ → tighter rulers → less error, but more bookkeeping.
- $g \to$ whole layer → cheapest bookkeeping, worst error with outliers.

---

## 4. Bits-per-weight (bpw) arithmetic

The stored cost of one weight isn't just 4 bits — each group also stores its
scale and zero point (typically FP16 = 16 bits each):

$$\text{bpw} = b + \frac{2 \times 16}{g} = 4 + \frac{32}{128} = 4.25$$

So "≈3 bpw" checkpoints (like this build's — see
[iiusi0n](../iiusi0n/README.md)) are *below* 4.25 because some tensors (the
MTP head, norms-adjacent layers, the PLE) stay in BF16 and the average mixes
formats; the quantized matrices themselves are ~4.25 bpw. The mental model to
keep: **overhead per weight = 32 bits ÷ group size.**

---

## 5. Packing: 4 bits in an int32

GPUs have no 4-bit arithmetic type, so 8 four-bit values are *packed* into
one 32-bit integer (LSB first — patch
[0001](patches/0001-torch-fallback-marlin-repack.md) shows the exact bit
math). Extracting value $i$ of word $j$:

```
q = (word >> (4*i)) & 0b1111
```

That's a right-shift then a 4-bit mask — the same trick as reading bytes out
of a 32-bit number. The kernel then does the decompression
$\hat w = \Delta(q - Z)$ in registers, where it's nearly free, and feeds
16-bit values to the tensor cores. This is exactly the "W4A16" contract:
**4-bit storage, 16-bit compute** ([06 · Marlin](06-marlin-and-repack.md)).

---

## 6. AWQ in one paragraph of algebra

AWQ ([arXiv:2306.00978](https://arxiv.org/abs/2306.00978)) noticed that a
handful of *input channels* carry huge activations. Since the layer computes
$y = \sum_i x_i w_i$, you can multiply channel $i$'s weights by any $s_i > 0$
and divide $x_i$ by $s_i$ — the product is unchanged:

$$x_i w_i = \left(\frac{x_i}{s_i}\right)\,(s_i w_i)$$

In exact arithmetic this is the identity; in *quantized* arithmetic it's a
rescue: scaling an outlier channel's weights **up** by $s_i$ shrinks their
quantization error relative to their importance, and the division on the
activation side is done in BF16 where it's harmless. AWQ grid-searches the
$s_i$ to minimize output error. No new math beyond §2 — just noticing that
*multiplying and dividing by the same number* is a free move that changes
*where the rounding error lands*.

> 📚 [AWQ paper](https://arxiv.org/abs/2306.00978) §3 has the derivation; the
> key insight figures are worth the skim. [AutoRound (arXiv:2309.05516)](https://arxiv.org/abs/2309.05516)
> replaces the whole "choose the rounding" question with gradient descent on
> the real loss — sign-gradient updates $w \pm \Delta/2$ to minimize output
> error; conceptually it's §2's rounding problem with a search instead of a
> formula.

---

## 7. Error accumulation — why per-weight bounds aren't enough

A layer computes $y = W\mathbf{x}$: every output entry is a dot product of
length $d_{in}$ (often 2560+). If each weight errs by up to $\Delta/2$, the
*worst-case* output error grows like the dot product of the error vector with
$\mathbf{x}$ — potentially $\sqrt{d_{in}} \cdot \frac{\Delta}{2} \cdot \lVert \mathbf{x}\rVert$
for random errors (errors partially cancel; that's the $\sqrt{\cdot}$). Deep
stacks compound it. This is the motivation for the next file: **don't choose
roundings independently — let later weights compensate for earlier mistakes**,
weighted by what the data actually cares about. That weighting is the
Hessian.
