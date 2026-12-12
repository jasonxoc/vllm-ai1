# 📐 GPTQ's math — Hessians, error compensation, and a gentle dose of calculus

Source chapter: [05 · Quantization fundamentals](05-quantization-fundamentals.md)
Prerequisite: [math_quantization_affine](math_quantization_affine.md) (rounding, scales, groups)
Companions: [math_roofline](math_roofline.md)

This is the hardest file in the reference, and it's still doable with
high-school algebra *plus* one new idea (a derivative) explained from
scratch. GPTQ ([Frantar & Alistarh, arXiv:2210.17323](https://arxiv.org/abs/2210.17323))
is how this build's INT4 checkpoint was quantized (by its AutoRound cousin —
same output format, different rounding strategy, see §7).

---

## 1. The setup: a layer as a function

A linear layer maps input vector $\mathbf{x}$ (length $d_{in}$) to output
$W\mathbf{x}$. We must replace $W$ by a quantized $\hat W$ (rules from
[math_quantization_affine](math_quantization_affine.md)). The *right* way to
measure the damage is not "how far are the numbers?" but:

$$\text{damage} = \big\lVert\, W\mathbf{x} - \hat W\mathbf{x} \,\big\rVert^2 \quad\text{averaged over real inputs } \mathbf{x}$$

—"how different are the layer's *outputs* on real data?" A weight error in a
direction the data never excites is free; an error in a direction the data
uses constantly is expensive.

---

## 2. Derivatives, from zero

A **derivative** measures how fast a function's output changes when you nudge
its input. For $f(x) = x^2$: nudge $x$ by a tiny $h$; the output changes by
about $2x \cdot h$, so the derivative is $f'(x) = 2x$. Geometrically: the
slope of the curve at that point. Rules you need:

- $\frac{d}{dx}(ax) = a$ (a straight line's slope is its steepness)
- power rule: $\frac{d}{dx}x^2 = 2x$
- **second derivative**: differentiate again — $f''(x) = 2$ for $x^2$. The
  second derivative says *how the slope itself curves* — whether you're at a
  valley bottom, a ridge, or somewhere in between.

> 🎥 **Visual:** 3Blue1Brown, [Essence of Calculus — Ch. 1–4](https://www.3blue1brown.com/lessons/essence-of-calculus)
> (derivatives as instantaneous rate of change, visualized); [Khan Academy: derivatives at a point](https://www.khanacademy.org/calculus/1x9ad8434d80925d3:definitions-of-derivatives-in-calculus/v/derivative-of-a-function-at-a-point-intuition).

### The key fact: quadratic functions are fully described by their second derivatives

A single-variable quadratic $f(x) = \tfrac{1}{2}a x^2$ has slope $ax$ and
constant curvature $a$. In *many* variables ($\mathbf{e} = W - \hat W$, a
whole matrix of errors), a quadratic loss looks like

$$L(\mathbf{e}) = \tfrac{1}{2}\,\mathbf{e}^\top H\, \mathbf{e}$$

where $H$ is a **matrix of second derivatives** — the *Hessian*. Each entry
$H_{ij}$ = "how much does the slope in direction $i$ change when I move in
direction $j$?" The Hessian is the curvature landscape of the loss: big
eigen-directions = cliffs (errors there are punished), small ones = plateaus
(errors there are free).

> 🎥 **Visual:** 3Blue1Brown's [gradient descent video](https://www.3blue1brown.com/lessons/gradient-descent) is for training; for curvature itself see
> [Seeing Theory: gradient descent surfaces](https://seeing-theory.brown.edu/gradient-descent/index.html) and
> the [Hessian matrix (Wikipedia)](https://en.wikipedia.org/wiki/Hessian_matrix) with its 2-D example plot.

---

## 3. Where $H = 2X^\top X$ comes from (the 10-minute derivation)

Feed calibration data: stack $n$ real input vectors as rows of matrix
$X$ (shape $n \times d_{in}$). The damage over all of them is

$$L(W) = \sum_{\text{rows } \mathbf{x}} \lVert \Delta W\, \mathbf{x} \rVert^2 \qquad (\Delta W = W - \hat W)$$

Take one output entry, say output row $r$: the error in it is the scalar
$\Delta W_{r,:}\cdot \mathbf{x}$ (a dot product). Its square, summed over the
$n$ samples:

$$L_r = \sum_{k=1}^{n} \big(\Delta W_{r,:}\,\mathbf{x}_k\big)^2$$

**Find the curvature.** Perturb one weight $\Delta W_{r,j}$ by $\epsilon$ and
expand:

$$\big(\cdots + \epsilon\, x_{k,j}\big)^2 = (\cdots)^2 + 2\epsilon\, \Delta W_{r,j} x_{k,j} + \epsilon^2 x_{k,j}^2$$

The $\epsilon^2$ coefficient, summed over samples, is $\sum_k x_{k,j}^2$ —
and $\sum_k x_{k,j}^2$ is *exactly* the $(j,j)$ entry of $X^\top X$ (multiply
the matrix by its transpose: entry $(j,j)$ = dot product of column $j$ with
itself = sum of squares). Off-diagonals $\sum_k x_{k,j}x_{k,l}$ fill in the
rest. Accounting for the $\tfrac12$ convention and the factor 2 from
differentiating a square:

$$\boxed{H = 2\,X^\top X}$$

No calculus beyond expanding a square! $X^\top X$ ("the Gram matrix") just
counts *how often each pair of input channels is jointly active* in the
calibration data. A channel that's always huge gets big $H$ entries → its
weights get quantized carefully.

> 🎥 **Visual:** [Gram matrix intuition](https://en.wikipedia.org/wiki/Gram_matrix) (dot products of columns = pairwise similarity);
> 3Blue1Brown, [Dot products](https://www.3blue1brown.com/lessons/dot-products) again — columns of $X$ as arrows, $X^\top X$ as their pairwise alignments.

---

## 4. The compensation trick (OBQ → GPTQ)

Now the actual algorithm. Quantize the weights **one column at a time**
(left to right). When column $q$ gets rounded, it picks up an error

$$\varepsilon_q = w_{:,q} - \hat w_{:,q} \qquad (\text{at most } \Delta/2 \text{ per entry})$$

**Key insight:** the weights to the *right* of $q$ haven't been quantized
yet. We can adjust *them* to cancel part of $\varepsilon_q$'s damage — the
optimal adjustment (derived by minimizing the quadratic loss of §3 over the
remaining columns, i.e. setting the derivative to zero) is:

$$W_{:,\,j:j+g} \;\leftarrow\; W_{:,j:j+g} \;-\; \frac{\varepsilon_q}{[H^{-1}]_{qq}}\; [H^{-1}]_{q,\,j:j+g}$$

Read it plainly:

- $\varepsilon_q$ — the mistake just made.
- $[H^{-1}]_{q,\,j:j+g}$ — a lookup telling you *which remaining columns are
  correlated with column $q$ in the data* (if channels $q$ and $j$ move
  together in $X$, then fixing $q$'s mistake via $j$ costs little).
- Dividing by $[H^{-1}]_{qq}$ — a normalization so the correction is exactly
  the size that minimizes the quadratic.

The remaining columns absorb the error *for free* (in the loss's eyes), and
by the time you reach them, they're already partly pre-corrected. This is
**OBQ** (exact-optimal brain quantization) made efficient: GPTQ's actual
contributions are (a) doing all these updates in blocks via a Cholesky
decomposition instead of one-at-a-time (same math, ~1000× faster), and
(b) **act-order**: first permute columns by descending activation magnitude
so the biggest channels are quantized when the most compensation budget
exists (the `desc_act` flag in checkpoints; the
[torch fallback of patch 0001](patches/0001-torch-fallback-marlin-repack.md)
preserves the resulting layout bit-for-bit).

### What GPTQ minimizes, in one line

$$\lVert W X - \hat W X\rVert_2^2 \;=\; \mathrm{tr}\!\big((W-\hat W)\, H\, (W-\hat W)^\top\big)$$

(the trace, $\mathrm{tr}$, sums a matrix's diagonal — here it's just "total
squared output error over all outputs and samples", rewritten in matrix
form). Compare to naive rounding, which minimizes $\lVert W - \hat W\rVert^2$
— raw distance, *ignoring the data*. Same $\Delta/2$ per-weight bound; wildly
different output quality, because of *where* the errors land.

> 📚 [GPTQ paper](https://arxiv.org/abs/2210.17323) — §2 has the Cholesky reformulation;
> [Frantar's GPTQ-v2 blog](https://frantar.me/blog/gptq-v2/) re-derives it cleanly;
> [the GPTQ repo](https://github.com/IST-DASLab/gptq) is ~200 lines of readable reference implementation.

---

## 5. A 3-dimensional toy example

Take $d_{in} = 2$, calibration vectors $\mathbf{x} = [1, 0], [0.9, 0.1], [1, 0.1]$
(channel 1 almost always active, channel 2 rarely). Then

$$X^\top X \approx \begin{bmatrix} 2.81 & 0.19 \\ 0.19 & 0.02 \end{bmatrix}$$

Channel 1 has ~100× the "energy" of channel 2. Quantizing channel 1's weight
by $\Delta/2$ hurts ~100× more than channel 2's — and the Hessian entries
make that arithmetic explicit, so the compensation moves error from the
expensive direction to the cheap one. Run the numbers with a calculator and
the $H^{-1}$ correction literally shuffles the mistake into the rarely-used
channel.

---

## 6. Why any of this matters for *serving* on sm_80

The chain: INT4 weights → 4× fewer bytes → decode (a
[memory-bound](math_roofline.md) regime) gets ~4× faster → but only if the
quantized model still *works*. GPTQ/AutoRound is the quality machinery that
makes the 4× real rather than theoretical. Patch [0006](patches/0006-autoround-gptq-moe-routing.md)
exists because MoE checkpoints misrouted under this format; patch
[0001](patches/0001-torch-fallback-marlin-repack.md) because the *layout*
GPTQ produces must be repacked for the [Marlin](06-marlin-and-repack.md)
kernel — bit-exactly.

---

## 7. AutoRound: same destination, different compass

AutoRound ([arXiv:2309.05516](https://arxiv.org/abs/2309.05516),
[Intel's repo](https://github.com/IntelPython/auto_round)) skips the Hessian
and instead **simulates quantization during a few hundred training-like
steps**, flipping each weight's rounding up/down by sign of the gradient of
the *real output error* (that's why it needs the calculus in §2 for real:
"gradient" = first derivative = direction of steepest increase). It emits the
same GPTQ file format, which is why vLLM loads it through the same
[`auto_gptq.py`](../src/vllm/model_executor/layers/quantization/auto_gptq.py)
path. For this reference: treat "GPTQ-format" as the *container* and GPTQ /
AWQ / AutoRound as interchangeable *rounding strategies* that fill it.
