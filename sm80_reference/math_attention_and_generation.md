# 📐 The math of attention & generation — from high-school algebra to a transformer layer

Source chapter: [02 · How vLLM runs inference](02-how-vllm-runs-inference.md)
Companions: [math_roofline](math_roofline.md) · [math_kv_quantization](math_kv_quantization.md) · [math_sparse_attention](math_sparse_attention.md)

This is the "everything starts here" math file. No calculus needed — only
algebra, basic probability, and the idea of a *function that turns a list of
numbers into another list of numbers*. Every symbol is introduced before it
is used, with a tiny numeric example.

> **How the math renders:** these files use `$…$` / `$$…$$` (KaTeX/MathJax),
> the format GitHub, VS Code, and most static-site generators render
> natively. If you see raw dollar signs, your viewer needs KaTeX — see
> [GitHub's math support announcement](https://github.blog/2022-05-19-math-support-for-scientific-notation-on-github/)
> or [KaTeX's supported-functions list](https://katex.org/docs/supported.html).

---

## 0. The cast of characters

**A number, a list of numbers, and a table of numbers.**

- A *scalar* is one number: $3$, $-0.5$.
- A *vector* is an ordered list of numbers: $\mathbf{h} = [0.2,\ -1.1,\ 0.7]$.
  In a transformer, a vector is called a **hidden state**; its length
  ($d_{\text{model}}$, e.g. 2560 in this build's model) is the "size" of the
  model's working memory for one token.
- A *matrix* $W$ is a rectangular table of numbers. If it has $d_{out}$ rows
  and $d_{in}$ columns, then $W\mathbf{x}$ turns an input vector of length
  $d_{in}$ into an output vector of length $d_{out}$.

**How a matrix multiplies a vector.** The rule is: each output entry is a
*dot product* of one row of the matrix with the whole vector. A dot product
means "multiply position-by-position and add everything up":

$$\mathbf{a}\cdot\mathbf{b} = a_1 b_1 + a_2 b_2 + \cdots + a_n b_n$$

Tiny example — row $[2,\ 1]$ times vector $[3,\ 4]^{\mathsf T}$ is $2\cdot 3 + 1\cdot 4 = 10$.
Doing this for every row stacks the results into the output vector. That's
*all* a "linear layer" (the bulk of a transformer's parameters) is:

> 🎥 **Visual:** 3Blue1Brown, [Essence of Linear Algebra — Ch. 2: Linear
> transformations & matrices](https://www.3blue1brown.com/lessons/linear-transformations)
> and [Ch. 3: Matrix multiplication as composition](https://www.3blue1brown.com/lessons/matrix-multiplication).
> Khan Academy, [Matrix multiplication overview](https://www.khanacademy.org/math/precalculus/x9e81a4f9838efdf:matrices/x9e81a4f9838efdf:matrix-vector-and-linear-transformations/v/matrices-and-linear-transformations).

**A function.** A function eats an input and returns an output using a fixed
recipe: $f(x) = x^2$. Everything below — attention, an MLP, the whole model —
is one giant recipe (a *function*) built by chaining these small steps. The
model's "training" chose the matrices $W$; "inference" just *evaluates* the
recipe.

---

## 1. From tokens to vectors

Text is chopped into **tokens** (piecewords like `"un"`, `"believable"`,
`"ing"`). Each token id is just an integer. The model's first step turns the
integer into a vector by **lookup**: think of a big table with one row per
vocabulary token; row #48210 *is* the vector for that token.

$$\text{embedding} = E[x_t] \qquad (E \text{ is the table}, x_t \text{ the token id})$$

There is no arithmetic yet — just "fetch the row". (A fun equivalent: multiply
a one-hot vector — all zeros except a 1 in position $x_t$ — by the table; a
matrix times a one-hot vector *selects* the corresponding column. This
"selection as multiplication" viewpoint returns in
[math_ple_ngram_embedding](math_ple_ngram_embedding.md).)

---

## 2. One transformer layer

Each layer takes the current hidden state $\mathbf{h}$ (a vector) and refines
it:

$$\mathbf{h}' = \mathbf{h} + \mathrm{Attn}(\mathrm{Norm}(\mathbf{h})), \qquad
\mathbf{h}'' = \mathbf{h}' + \mathrm{MLP}(\mathrm{Norm}(\mathbf{h}'))$$

Read right-to-left:

1. $\mathrm{Norm}(\mathbf{h})$ — rescale the vector so its entries have a
   controlled overall size (root-mean-square: divide by
   $\sqrt{\frac{1}{d}\sum_i h_i^2}$, roughly "divide by the vector's typical
   magnitude"). This keeps numbers from exploding or vanishing as they pass
   through dozens of layers.
2. $\mathrm{Attn}(\cdot)$ — the attention step (§3): mix information from
   *other tokens'* vectors into this one.
3. $\mathbf{h} + \dots$ — **add** the result to the original vector. This is
   the *residual connection*: the hidden state is a "stream" that each layer
   *adds to*, never replaces. Vector addition is entry-by-entry:
   $[1,2]+[0.5,-2] = [1.5,\ 0]$.
4. The MLP is the same pattern with a different recipe: stretch the vector
   wider ($\mathbf{h} \to W_{up}\mathbf{h}$, e.g. 2560 → 10240), bend it with
   a nonlinear "gate" function (like $\max(0,x)$ or the smooth silu), then
   squeeze back ($W_{down}$), and add to the stream. The nonlinearity is what
   lets deep stacks represent complicated functions — without it, all the
   matrix multiplications would collapse into one matrix.

> 🎥 **Visual:** 3Blue1Brown, [But what is a neural network?](https://www.3blue1brown.com/lessons/neural-networks)
> and [Intuitively, what is backpropagation?](https://www.3blue1brown.com/lessons/backpropagation) (training context).
> Jay Alammar, [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — the canonical picture of exactly this layer.

---

## 3. Attention, step by step

Attention answers: *"for this token, which earlier tokens matter, and how
much of their information should flow into me?"*

### 3.1 Queries, keys, values

The hidden state is projected three ways (three matrix multiplications):

$$\mathbf{q} = W_Q\mathbf{h}, \qquad \mathbf{k} = W_K\mathbf{h}, \qquad \mathbf{v} = W_V\mathbf{h}$$

Think **query / key / value** like a search:

- $\mathbf{q}$ (query) — what this token is *looking for*;
- $\mathbf{k}$ (key) — what each token is *labeled with*;
- $\mathbf{v}$ (value) — the *information* each token will contribute if
  selected.

The same token plays all three roles depending on whose perspective you take:
when token #7 attends to token #3, token #3 supplies its $\mathbf{k}$ and
$\mathbf{v}$ while token #7 supplies its $\mathbf{q}$.

### 3.2 Similarity = dot product

How well does query $\mathbf{q}$ match key $\mathbf{k}_j$? The **dot
product**:

$$s_j = \mathbf{q}\cdot\mathbf{k}_j = \sum_{i=1}^{d} q_i\, k_{j,i}$$

Geometrically, $\mathbf{a}\cdot\mathbf{b} = \lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert\cos\theta$ —
big when the vectors point the same way, zero when perpendicular, negative
when opposite. The dot product is a *similarity score*.

> 🎥 **Visual:** 3Blue1Brown, [Dot products](https://www.3blue1brown.com/lessons/dot-products) — projections, cosine, and why the formula means "alignment".

### 3.3 Scaling: why divide by $\sqrt{d_k}$

If the entries of $\mathbf{q}$ and $\mathbf{k}$ are roughly random numbers of
size ~1, then the sum of $d_k$ products has *standard deviation* ≈ $\sqrt{d_k}$
(variances of independent sums add; standard deviation is the square root of
variance — high-school statistics). With $d_k = 128$, scores would routinely
hit ±11 or so. Large scores are a problem because the next step is an
exponential (§3.4), which overflows / saturates. Dividing by $\sqrt{d_k}$
rescales the standard deviation back to ~1:

$$\text{scaled score} = \frac{\mathbf{q}\cdot\mathbf{k}_j}{\sqrt{d_k}}$$

### 3.4 Softmax: scores → percentages

The **softmax** turns any list of scores into a list of *probabilities*
(nonnegative, summing to 1) that preserves ordering:

$$\mathrm{softmax}(s)_j = \frac{e^{s_j}}{\sum_{j'} e^{s_{j'}}}$$

Plain English: exponentiate every score (this makes everything positive and
amplifies gaps), then divide each by the total so they sum to 1. Worked
example with scores $[1, 3, 2]$:

| $j$ | $s_j$ | $e^{s_j}$ | softmax |
|---|---|---|---|
| 1 | 1 | 2.72 | 0.09 |
| 2 | 3 | 20.1 | **0.69** |
| 3 | 2 | 7.39 | 0.25 |

The biggest score dominates, but everything keeps a nonzero share — the model
can hedge. Notice softmax only cares about *differences* between scores
(shifting all scores by a constant changes nothing — a useful fact to verify
yourself from the formula).

> 🎥 **Visual:** [Desmos: plot $e^x$](https://www.desmos.com/calculator) next to a bar chart of the example above;
> 3Blue1Brown's [softmax intuition in "Attention in transformers, visually explained"](https://www.3blue1brown.com/lessons/transformers) (Chapter 6 of his transformer series).

### 3.5 The causal mask

Token #7 may attend to tokens #1…#7 but **not** #8…#T — the future doesn't
exist yet. The mask $M$ is just $-\infty$ in the forbidden positions; since
$e^{-\infty} = 0$, masked positions get probability exactly 0 after softmax.
In matrix language the whole step is:

$$\mathrm{Attn}(Q,K,V) = \mathrm{softmax}\!\Big(\frac{QK^{\mathsf T}}{\sqrt{d_k}} + M\Big)V$$

where $Q, K, V$ stack all tokens' query/key/value vectors as *rows* of
matrices. Read the pieces:

- $QK^{\mathsf T}$ — every query against every key: entry $(i, j)$ is the
  score $\mathbf{q}_i \cdot \mathbf{k}_j$. ($X^{\mathsf T}$, the *transpose*,
  flips rows and columns.)
- softmax — applied **row by row** (each token gets its own probability
  distribution).
- $\times V$ — each token's output is a **weighted average of the value
  vectors**, weights = attention probabilities. Weighted average =
  $\sum_j p_j \mathbf{v}_j$ — multiply each value by its weight and add.

### 3.6 Grouped-query attention (GQA)

Computing a separate $\mathbf{k},\mathbf{v}$ per query head is expensive in
*memory*. GQA lets several query heads **share** one key/value head: e.g. 32
query heads but 8 KV heads. This shrinks the cache (and the memory traffic)
by 4× with barely any quality change —
[Ainslie et al., arXiv:2305.13245](https://arxiv.org/abs/2305.13245).

> 🎥 **Visual:** 3Blue1Brown transformer series,
> [Attention in transformers, visually explained](https://www.3blue1brown.com/lessons/transformers).

---

## 4. Generating text: the loop

The final layer's vector $\mathbf{h}$ is turned into a score for **every
vocabulary token** by one more matrix multiply, $W_{\text{lm}}\mathbf{h}$
(the *LM head* — shape: vocab-size × hidden-size), then softmaxed into a
probability distribution, then one token is *sampled* from it (temperature
rescales the scores before sampling: lower temperature sharpens the softmax,
higher flattens it — see [math_speculative_decoding](math_speculative_decoding.md)
for probability mechanics). That token is appended and the whole thing runs
again:

$$P(x_t \mid x_1,\dots,x_{t-1}) = \mathrm{softmax}(W_{\text{lm}}\,\mathbf{h}_t^{(L)})$$

This "run the whole model, emit one token, repeat" loop is why serving speed
matters so much: $L$ layers × every token.

---

## 5. Prefill vs decode — the same math, two regimes

Process a $T$-token prompt ("prefill") versus extend by one token ("decode"):

| | prefill | decode |
|---|---|---|
| tokens through the matrices at once | $T$ (e.g. 2000) | 1 (or a few with spec decode) |
| matrix shape | $[T{\times}d] \times [d{\times}d']$ | $[1{\times}d] \times [d{\times}d']$ |
| attention | every token vs every earlier token: ~$T^2/2$ score entries | 1 query vs $T$ cached keys: $T$ entries |
| bottleneck | raw compute (FLOPs) | reading weights & cache from memory |

The FLOP count for any matrix product $[M{\times}K]\times[K{\times}N]$ is
$2MNK$ (each of the $MN$ output entries needs $K$ multiplies + $K$ adds ≈
$2K$ operations). For decode, $M=1$ makes this tiny — the *bytes moved*
(the $K \times N$ weight matrix) don't shrink. That asymmetry is the whole
story of [math_roofline](math_roofline.md).

---

## 6. Why we cache K and V (the $O(t^2)$ argument)

Suppose at step $t$ we *didn't* cache. Token $t$'s attention must compute
keys for all $t$ previous tokens — and token $t{+}1$ recomputes those same
$t$ keys plus one more. Total key computations over a $T$-token generation:

$$1 + 2 + 3 + \cdots + T = \frac{T(T+1)}{2} \;\approx\; \tfrac{1}{2}T^2$$

(the famous "sum of the first $T$ integers" — pair first+last, second+second-last,
each pair sums to $T+1$, there are $T/2$ pairs). Caching turns each step into
$O(T)$ *reading* instead of $O(T)$ *recomputing*, and total work linear in
$T$. The cache itself costs memory — that's the trade
[math_kv_quantization](math_kv_quantization.md) shrinks.

Bytes for the cache, concretely, per layer:

$$\text{bytes} = \underbrace{2}_{K \text{ and } V} \times\; \underbrace{T}_{\text{tokens}} \times\; \underbrace{n_{kv}}_{\text{KV heads}} \times\; \underbrace{d_{head}}_{\text{dim per head}} \times\; \underbrace{2}_{\text{BF16 = 2 bytes}}$$

With $T = 262{,}144$ (this build's context), that number is large enough to
motivate INT8 (half) — see [math_kv_quantization](math_kv_quantization.md).

> 📚 **Reference:** Vaswani et al., [Attention Is All You Need (arXiv:1706.03762)](https://arxiv.org/abs/1706.03762) — the original; §3.2 has the scaled dot-product with the $\sqrt{d_k}$ motivation.
> [The Transformer Inference Arithmetic](https://faroit.com/transformer-inference-arithmetic/) — the prefill/decode FLOP math done carefully.
> [PyTorch: Transformer inference arithmetic](https://pytorch.org/blog/transformer-inference-arithmetic/) — where the bytes-per-token formulas above come from.
