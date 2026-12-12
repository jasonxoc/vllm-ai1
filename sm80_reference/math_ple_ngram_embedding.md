# 📐 The PLE table — n-grams, lookup-as-multiplication, and adding vectors to memory

Source chapter: [09 · PLE n-gram embeddings](09-ple-ngram-embeddings.md)

The PLE ("n-gram embedding") layer contributes a term like

$$\mathbf{h} \leftarrow \mathbf{h} + W_v\,\mathrm{Norm}\big(\mathrm{concat}_j\ T[\mathrm{key}_j]\big)$$

to the hidden state. Every symbol here is elementary once unpacked — and the
unpacked version explains *why a model would carry a 95 GiB table*.

---

## 1. What an n-gram is

An **n-gram** is just "the last $n$ tokens, kept together as one thing."
For the text `the cat sat`, the 2-grams near the end are `cat sat`; the
3-gram is `the cat sat`. The PLE builds several n-gram *keys* from the recent
context (different lengths $n$, and different *heads* = different arrangements
of the same window — see `heads_per_ngram`, `ngram_heads_vocab_sizes` in
[`ple_ngram_ids`](../src/vllm/models/qwen4_exp/common/ops/ple.py)), hashes
each key to an integer index, and looks each index up in the table $T$.

Why would that help? Because a *lot* of language is exact repetition —
names, code identifiers, quoted passages, tool output, formatting. The
transformer can only rebuild `"Gpt_4o"` compositionally from `G`, `pt`, `_`,
`4`, `o`; the table can hand back a purpose-built vector for the exact
string in one step. It's a learned, content-addressable cache of surface
forms — the same family as k-nearest-neighbors language models
([Kandle et al., arXiv:1911.00172](https://arxiv.org/abs/1911.00172)).

---

## 2. Lookup as multiplication (the one-hot trick)

The table $T$ has $N$ rows (hundreds of millions — that's the 95.37 GiB:
$N \times d_{emb} \times 2$ bytes in BF16). Fetching row #12345 can be written
as a matrix product:

$$T[\mathrm{key}] \;=\; T\,\mathbf{e}_{\mathrm{key}}$$

where $\mathbf{e}_{\mathrm{key}}$ is a **one-hot vector** — all zeros except
a 1 in position 12345. Multiply any matrix by a one-hot vector and you
*select* the matching row: every other column's contribution is zeroed by the
zeros, and the 1 lets exactly one row through. ("Matrix × one-hot = column
selection" — verify with a $2\times 2$ example:
$\begin{bmatrix}a&b\\c&d\end{bmatrix}\begin{bmatrix}0\\1\end{bmatrix} = \begin{bmatrix}b\\d\end{bmatrix}$.)
Real code does the direct gather (faster), but the equivalence explains why
"embedding" and "matrix multiply" are the same object seen twice.

> 🎥 **Visual:** 3Blue1Brown, [Linear transformations and matrices](https://www.3blue1brown.com/lessons/linear-transformations) for "matrix as machine that consumes vectors";
> Jay Alammar, [word2vec explained](https://jalammar.github.io/illustrated-word2vec/) — the friendliest possible picture of "words as rows of a big table you look up".

---

## 3. Putting the formula together, left to right

$$\mathbf{h} \leftarrow \mathbf{h} + W_v\,\mathrm{Norm}\big(\mathrm{concat}_j\ T[\mathrm{key}_j]\big)$$

1. $T[\mathrm{key}_j]$ — fetch the table row for each of the layer's n-gram
   keys ($j$ ranges over the heads).
2. $\mathrm{concat}_j$ — line those rows up end to end into one long vector
   (concatenation = "glue lists together"). If each row is 128 wide and there
   are 4 heads, this is a 512-wide vector.
3. $\mathrm{Norm}(\cdot)$ — rescale it to a controlled magnitude
   (same idea as the norm in every transformer layer: divide by the vector's
   RMS size, so no single lookup can dominate).
4. $W_v(\cdot)$ — one matrix multiply ("value projection"): mix the glued
   vector down/around into the model's hidden width. This is where the layer
   *learns how to use* the lookups.
5. $\mathbf{h} + \cdots$ — **add into the residual stream**. Vector addition
   is entry-by-entry; conceptually the PLE *moves the point* representing
   this token's state a learned distance in the direction "this is a repeated
   surface form, here's its rich encoding." Layers downstream can then use
   that information like any other feature.

A small **short convolution** over recent positions (the layer's
"state" — a sliding window of the last few injected vectors, smoothed by
learned weights) prevents a single position's injection from being an all-or-
nothing event; think of it as a 3-frame average filter over the last few
tokens' injections.

---

## 4. Why the serving story follows from the math

- The operation is **pure selection + one small projection**: no dependence
  on the *length* of history, no per-token-pair work. The only expensive part
  is *fetching rows* — and rows are a few KB each, drawn from a skewed
  ("zipfian") hot set.
- That's precisely an access pattern that tolerates NVMe latency if reads are
  issued early: hence
  [SSD offload with Linux AIO](10-ssd-offload.md) and prefetch-during-previous-layer.
- The table is read-only and shared by all requests → it belongs on storage
  the whole engine shares, not in any one GPU's VRAM.

> 📚 [Qwen3-Next blog](https://qwenlm.github.io/blog/qwen3-next/) — the architectural family;
> [Product-key / memory-layer surveys (arXiv:2405.06228)](https://arxiv.org/abs/2405.06228) — broader context for learned lookup tables.
