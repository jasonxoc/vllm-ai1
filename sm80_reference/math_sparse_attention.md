# 📐 Sparse attention (QSA) — softmax over a selected subset, and the budget arithmetic

Source chapter: [12 · Attention & QSA](12-attention-and-qsa.md)
Prerequisite: [math_attention_and_generation](math_attention_and_generation.md) §3 (dense attention)

QSA keeps full-attention *quality* at a fraction of the *cost* by letting each
query attend to only a learned, budgeted subset of past tokens. The math here
is dense attention's softmax with a restriction — plus the bookkeeping that
makes the restriction cheap.

---

## 1. The restricted softmax

Dense attention (from [math_attention §3.5](math_attention_and_generation.md#35-the-causal-mask)):
every past token $j$ gets a score, softmax turns scores into weights, output
is the weighted average of values. QSA changes *which tokens participate*:

$$\mathbf{o}_t = \sum_{j \in \mathcal{S}_t} \frac{\exp\big(\mathbf{q}_t\cdot\mathbf{k}_j/\sqrt{d}\big)}{\sum_{j' \in \mathcal{S}_t} \exp\big(\mathbf{q}_t\cdot\mathbf{k}_{j'}/\sqrt{d}\big)}\ \mathbf{v}_j, \qquad |\mathcal{S}_t| \le \text{budget}$$

Two things to notice:

1. **The weights still sum to 1.** The softmax denominator runs over the same
   subset as the numerator, so $\sum_{j\in\mathcal S_t} p_j = 1$ exactly —
   it's still a weighted *average*, not a truncated sum that shrinks with
   context length. (If you instead softmaxed over everything and then dropped
   small terms, the weights would sum to *less* than 1 and outputs would
   scale wrongly — a classic implementation bug this form avoids.)
2. **The error is "what did I leave out?"** If the excluded tokens had small
   attention weights anyway, the output barely moves. The whole bet of sparse
   attention: for most queries, a tiny fraction of the context carries nearly
   all the attention mass. Empirically (and by design of the trained
   indexer) that's true — which is why the model can be *trained* with this
   restriction rather than approximating dense attention after the fact.

---

## 2. Choosing the subset: scoring and top-k

The subset $\mathcal{S}_t$ is picked by a small **indexer**: a cheap
projection scores every past token against the query,

$$s_j \approx \mathbf{q}_t \cdot \tilde{\mathbf{k}}_j \quad (\tilde{\mathbf{k}} = \text{compressed key, cheaper to score})$$

and keeps the highest scores. "Keep the highest" is **top-k selection** — no
calculus, just comparison; on GPUs it's done with partial sorts/bitonic
networks inside the metadata kernels.

### The two-level (hierarchical) budget

Scoring *every* past token exactly would itself cost $O(T)$ per query —
eating back the savings. So selection happens in two levels
([`qsa_hisparse.py`](../src/vllm/models/qwen4_exp/nvidia/qsa_hisparse.py)):

1. **Block level**: divide the context into blocks of, say, 64 tokens; score
   blocks coarsely; keep the best
   $\text{block\_topk} = \text{indexer\_budget} / \text{block\_size}$ blocks
   (literally the line in the metadata builder).
2. **Token level**: within the chosen blocks, score exactly and keep the best
   individual tokens up to the budget.

The approximation error compounds (a great token in a badly-scored block can
be missed), which is why the indexer's keys use the *exact* same RoPE
composition as the main attention (`apply_qsa_rope` in
[`qsa_indexer.py`](../src/vllm/models/qwen4_exp/nvidia/qsa_indexer.py)) —
if the scorer's geometry drifted from the attention's, rankings would be
systematically wrong.

---

## 3. The savings, as arithmetic

Dense decode attention reads $T$ key/value rows per query; QSA reads
`budget` rows (plus the indexer's cheap pass). At this build's extremes:

$$\frac{\text{QSA}}{\text{dense}} \approx \frac{\text{budget}}{T} = \frac{\text{e.g. } 2048}{262144} \approx 0.8\%$$

— a ~100× reduction in cache traffic *for the QSA layers*, at 262 k context.
Combined with [INT8 KV](math_kv_quantization.md) (another ~2×) and the split-K
kernel that actually saturates bandwidth at these thin shapes
([math_split_k_gemm](math_split_k_gemm.md)), that's how sparse full attention
fits on Ampere.

> 📚 [Native Sparse Attention / DeepSeek NSA (arXiv:2502.11089)](https://arxiv.org/abs/2502.11089) — the selection+compression design family;
> [Qwen3-Next blog](https://qwenlm.github.io/blog/qwen3-next/) — the gated-sparse variant this model extends;
> [StreamingLLM / attention sinks](https://arxiv.org/abs/2309.17453) — why early tokens matter disproportionately (and are usually force-included in the budget).

---

## 4. One-paragraph summary for the impatient

QSA = dense attention whose softmax runs over an indexer-chosen top-k subset
of past tokens (chosen block-then-token to keep selection cheap), with the
softmax renormalized over the subset so outputs stay properly averaged; the
indexer must share attention's exact positional-encoding geometry or the
ranking (and thus the whole approximation) degrades.
