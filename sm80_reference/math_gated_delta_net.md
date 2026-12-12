# 📐 Gated DeltaNet — the linear-attention state, explained with matrices as tables

Source chapter: [08 · Qwen4-Exp model](08-qwen4-exp-model.md)
Companion: [math_attention_and_generation](math_attention_and_generation.md) (dense attention)

Most of this model's layers are **not** transformers-attn; they carry a
fixed-size matrix "memory" updated once per token. This file explains the
update rule with matrices treated as *tables of numbers* — no abstract linear
algebra required.

---

## 1. The objects

- $\mathbf{k}_t, \mathbf{q}_t, \mathbf{v}_t$ — the key, query, value **vectors**
  of token $t$ (same idea as in dense attention; learned projections of the
  hidden state).
- $S_t$ — the **state**: a *table* (matrix) of shape $d_k \times d_v$. It is
  the layer's entire memory of the past — one fixed-size table, no matter how
  long the text gets. (Dense attention's memory grows without bound: one
  cached $k,v$ pair per past token.)

Two operations do all the work:

**Outer product** $\mathbf{k}\mathbf{v}^\top$ — take a column-vector and a
row-vector and stamp out a *table*: entry $(i, j)$ of the result is
$k_i \cdot v_j$. Every cell of the table is one "pairing" of a key coordinate
with a value coordinate. Geometrically it's the simplest possible memory:
"remember that key-pattern $k$ came with value-pattern $v$, written into the
table at the address $k$ points to."

$$\mathbf{k}\mathbf{v}^\top =
\begin{bmatrix} k_1 \\ k_2 \\ \vdots \end{bmatrix}
\begin{bmatrix} v_1 & v_2 & \cdots \end{bmatrix}
=
\begin{bmatrix}
k_1 v_1 & k_1 v_2 & \cdots \\
k_2 v_1 & k_2 v_2 & \cdots \\
\vdots
\end{bmatrix}$$

**Readout** $\mathbf{q}^\top S$ — multiply a row-vector by the table; the
result is a vector whose entry $j$ is $\sum_i q_i S_{ij}$ — "ask the memory
with pattern $q$, get back the values that were written against matching key
patterns." (It's just a matrix–vector product —
[math_attention §0](math_attention_and_generation.md) — with the table playing
the role of the weight matrix.)

> 🎥 **Visual:** 3Blue1Brown, [Matrices as linear transformations](https://www.3blue1brown.com/lessons/matrices-as-linear-transformations) and
> [Matrix multiplication as composition](https://www.3blue1brown.com/lessons/matrix-multiplication);
> for the outer-product-as-table view: [Wikipedia: Outer product](https://en.wikipedia.org/wiki/Outer_product) (with the column-times-row picture).

---

## 2. The update rule, piece by piece

$$S_t = S_{t-1}\big(\alpha_t (I - \beta_t\, \mathbf{k}_t\mathbf{k}_t^\top)\big) + \beta_t\, \mathbf{k}_t\mathbf{v}_t^\top$$

Read it as three acts, right to left:

### Act 1 — erase along the key: $(I - \beta_t\, \mathbf{k}_t\mathbf{k}_t^\top)$

$I$ is the **identity matrix** — the table with 1s down the diagonal and 0s
elsewhere; multiplying by it changes nothing (like multiplying a number by 1).
Subtracting $\beta_t \mathbf{k}_t\mathbf{k}_t^\top$ from $I$ builds an
operator that, when applied to the old state, **removes what was previously
stored at address $\mathbf{k}_t$**. Why that shape? Because
$\mathbf{k}_t^\top(\mathbf{k}_t\mathbf{k}_t^\top\text{-ish readout})$ pulls
out the component of memory aligned with $\mathbf{k}_t$ — the new token's
write *replaces* the old occupant of its address instead of smearing on top
of it. ($\beta_t \in [0,1]$, learned per token, controls how much replacement
happens: $\beta = 1$ full overwrite, $\beta = 0$ no write.)

This is the **delta rule** from 1960s adaptive-linear-algebra (Widrow-Hoff):
*write the new value, but first subtract the old value at that address.* It's
what makes the memory **editable** instead of append-only.

### Act 2 — decay everything: $\alpha_t$

Multiply the whole table by a scalar $\alpha_t \in (0, 1]$ (learned per
token): every memory entry shrinks a little. Old, unrefreshed facts fade;
recently written ones (which get *rewritten* at full strength each time their
address is visited) persist. This is exponential decay — the same mechanism as
radioactive half-life or a capacitor discharging: after $n$ steps untouched,
an entry is $\alpha^n$ of its original size.

### Act 3 — write: $+\ \beta_t\, \mathbf{k}_t\mathbf{v}_t^\top$

Stamp the new (key → value) pairing into the table.

### The readout

$$\mathbf{o}_t = \mathbf{q}_t^\top S_t$$

Ask the just-updated memory with the token's query pattern; receive a vector
of "what my past looks like, filtered by what I'm looking for." That vector
goes on to the rest of the layer exactly like dense attention's output would.

---

## 3. Why this is $O(1)$ — and what it costs

- **Memory**: the state is *one* $d_k \times d_v$ table per layer per request
  — constant, forever. Dense attention's cache grows by
  $2 n_{kv} d_{head}$ per token per layer
  ([math_attention §6](math_attention_and_generation.md#6-why-we-cache-k-and-v-the-o2-argument)).
- **Time per token**: one outer product ($d_k d_v$ multiply-adds), one
  matrix–scalar multiply, one readout ($d_k d_v$) — all $O(d_k d_v)$,
  independent of text length.
- **What you give up**: the table has finite "addresses" ($d_k$ of them,
  typically 128–256 per head). Past a certain amount of content, new writes
  collide with old ones (Act 1's erasure becomes lossy). That's *why* the
  model is **hybrid**: a minority of layers keep exact, unbounded
  (sparse-)attention — the [QSA layers](12-attention-and-qsa.md) — for
  retrieval that must never blur, while GDN layers carry the cheap gist.

> 📚 [Gated Delta Networks (arXiv:2412.06464)](https://arxiv.org/abs/2412.06464) — the paper this implements; §3 derives the rule from "delta rule + gating" exactly as above.
> [Qwen3-Next blog](https://qwenlm.github.io/blog/qwen3-next/) — the hybrid-mixture motivation.
> [Delta rule (Wikipedia)](https://en.wikipedia.org/wiki/Delta_rule) and [Widrow-Hoff / LMS](https://en.wikipedia.org/wiki/Least_mean_squares_filter) — the 1960 lineage.

---

## 4. Sanity check with numbers

Let $d_k = d_v = 2$, and suppose after 500 tokens the state is

$$S = \begin{bmatrix} 3 & 1 \\ -2 & 4 \end{bmatrix}$$

A new token arrives with $\mathbf{k} = [1, 0]^\top$, $\mathbf{v} = [5, -1]^\top$,
$\beta = 1$, $\alpha = 1$ (full replace, no decay):

1. Erase at address $[1,0]$: the operator $I - \mathbf{k}\mathbf{k}^\top =
   \begin{bmatrix} 1 & 0 \\ 0 & 1\end{bmatrix} - \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix} = \begin{bmatrix} 0 & 0 \\ 0 & 1\end{bmatrix}$.
   Applied to $S$: first *row* of $S$ is zeroed — the old memory at address
   $[1,0]$ (row 1 is "what's stored for key-direction 1") is gone.
2. Write: $+ \mathbf{k}\mathbf{v}^\top = \begin{bmatrix} 5 & -1 \\ 0 & 0 \end{bmatrix}$.
3. Result: $S_{new} = \begin{bmatrix} 5 & -1 \\ -2 & 4 \end{bmatrix}$ — the
   new fact replaced the old at that address; everything else untouched.

A query $\mathbf{q} = [1, 0]^\top$ then reads $\mathbf{q}^\top S_{new} = [5, -1]$
— straight back the value that was written. That's the whole mechanism:
addressable, overwritable, decaying memory in two matrix operations.
