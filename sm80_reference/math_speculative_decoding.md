# 📐 Speculative decoding — rejection sampling, proven from scratch

Source chapter: [13 · Speculative decoding](13-speculative-decoding.md)
Prerequisite: [math_attention_and_generation §4](math_attention_and_generation.md#4-generating-text-the-loop) (sampling from a distribution)

Speculative decoding's party trick: generate 3–5 tokens per step and *prove*
the result is distributed **exactly** as if the target model had generated
them one at a time. The proof is a 10-line probability argument. This file
does it slowly.

---

## 1. The setup

- The **target** model, given the current context, says: "next token is $x$
  with probability $p(x)$." (Expensive to evaluate — one full forward pass.)
- A cheap **drafter** guesses: "I bet the next token is $\hat{x}$, and if I
  were the model I'd have said it with probability $q(\hat x)$." (Cheap: a
  small head, or even a copy from recent context —
  [n-gram lookup](patches/0011-mtp-ngram-lookup-frontend.md).)

The naive approach — "just take the draft" — changes the output distribution
(we'd get the *drafter's* model, not the target's). Rejection sampling fixes
this with a coin flip and a backup plan.

---

## 2. The accept/reject rule

Draw the draft $\hat x \sim q$. Flip a biased coin: **accept** $\hat x$ with
probability

$$P(\text{accept}) = \min\!\left(1,\ \frac{p(\hat x)}{q(\hat x)}\right)$$

Plain English: *if the draft is something the target would have said at least
as often as the drafter claims, keep it; otherwise keep it only with the
fractional chance that the target's preference makes up the difference.*

**Case A: drafter is conservative** ($q(\hat x) \le p(\hat x)$ — the target
likes this token *more* than the drafter does). Then $p/q \ge 1$ and we always
accept. Makes sense: the target would never have rejected it.

**Case B: drafter is overconfident** ($q(\hat x) > p(\hat x)$). We accept with
probability $p/q < 1$ — we trim the drafter's excess.

### Worked example

Vocabulary of 3 tokens. Target: $p = [0.5, 0.3, 0.2]$. Drafter: $q = [0.2, 0.6, 0.2]$.

| draft $\hat x$ | drawn with prob $q$ | accept prob $p/q$ | overall accept $q \cdot p/q = p$ |
|---|---|---|---|
| A | 0.2 | $\min(1, 0.5/0.2)=1$ | 0.2 |
| B | 0.6 | $\min(1, 0.3/0.6)=0.5$ | 0.3 |
| C | 0.2 | $\min(1, 0.2/0.2)=1$ | 0.2 |

Total acceptance: 0.7. And notice the beautiful column: each token's overall
acceptance is exactly $p(x)$ — the *target's own probability*. That's not a
coincidence; it's the next section.

---

## 3. What happens on rejection — and why the output is exactly $p$

When a token is rejected, we **resample from the leftover distribution** —
the target's preferences minus what the drafter already covered, rescaled to
sum to 1:

$$r(x) = \frac{\big(p(x) - q(x)\big)_+}{\sum_{x'} \big(p(x') - q(x')\big)_+}$$

where $(z)_+ = \max(z, 0)$ keeps only the positive leftovers (tokens the
target likes *more* than the drafter did — the ones the rejection "owes" us).
Then discard all remaining drafts and continue from the corrected token.

**The proof that output $= p$, for one token.** Pick any token $x$. It leaves
the round as the emitted token in exactly two ways:

1. *Drafted and accepted:* probability $q(x) \cdot \min\big(1, \tfrac{p(x)}{q(x)}\big) = \min\big(q(x), p(x)\big)$.
2. *Someone else drafted (or nothing) and it's resampled:* probability
   $(1 - \text{accept-total}) \cdot r(x)$.

For Case A tokens ($q \le p$): way 1 gives $q(x)$; the leftover math shows
way 2 contributes $p(x) - q(x)$, total $p(x)$. ✓
For Case B tokens ($q > p$): way 1 gives $p(x)$, and way 2 contributes
nothing (the leftover $(p - q)_+$ is zero for them), total $p(x)$. ✓

Every token comes out with probability exactly $p(x)$ — the *target's*
distribution, guaranteed. The speedup is free of distributional lies.

> 📚 [Speculative Sampling (Chen et al., arXiv:2302.01318)](https://arxiv.org/abs/2302.01318) — §1–2, the same proof, published independently a day after;
> [Speculative Decoding (Leviathan et al., arXiv:2211.17192)](https://arxiv.org/abs/2211.17192) — the efficiency analysis;
> [Rejection sampling (Wikipedia)](https://en.wikipedia.org/wiki/Rejection_sampling) with the classic dartboard picture — worth 5 minutes, it's the same idea in 2-D.

---

## 4. How much speedup? (the geometric series)

Let $\beta$ = average per-token acceptance probability, and $k$ = draft
length. The number of tokens emitted per round is $1 + (\text{accepted drafts})$:
accepted-drafts-count is "how many consecutive successes before the first
failure" — a **geometric distribution**, whose expected value is

$$\mathbb{E}[\text{tokens per round}] = \frac{1 - \beta^{\,k+1}}{1 - \beta}$$

(derivation: sum $\sum_{i=0}^{k} i \cdot P(\text{first } i \text{ ok, then fail}) + (k+1) P(\text{all } k \text{ ok})$ —
or more simply: each of the $k$ drafts contributes $\beta^i$ to the expected
count — draft $i$ is only emitted if drafts $0..i{-}1$ all succeeded.)

Each round costs one target forward pass over $\sim k{+}1$ positions plus the
drafter's overhead $c$ per draft. If a target pass is roughly flat in cost
over small $k$ (the
[memory-bound](math_roofline.md) regime — reading weights dominates, and
$k{+}1$ positions share one read), then:

$$\text{speedup} \approx \frac{\mathbb{E}[\text{tokens per round}]}{1 + c\,k}$$

| $\beta$ | $k=3$ | $k=5$ | comment |
|---|---|---|---|
| 0.6 | 1.96 / 2.2 ≈ 0.9× at $c{=}0.1$ | ~1.0× | drafter too weak / too long |
| 0.8 | 2.4 / 1.3 ≈ 1.9× | 2.9 / 1.5 ≈ 1.9× | decent |
| 0.95 | 3.4 / 1.3 ≈ 2.6× | 4.4 / 1.5 ≈ 2.9× | the good life (MTP on repetitive text) |

This table *is* the tuning guide from
[13 §7](13-speculative-decoding.md#7-enabling--tuning): acceptance below
~0.6 means the drafter costs more than it earns; longer drafts multiply
$\beta$ (joint acceptance is a product) against linear overhead.

---

## 5. Why it's *especially* right for sm_80

On a memory-bound GPU, a target forward over 1 token and over 4 tokens move
nearly the same bytes (one weight read either way —
[math_roofline §3](math_roofline.md#3-intensity-of-a-matrix-product)). The
verify pass is therefore *almost free* extra width, and every accepted draft
is a token you didn't pay a full weight-read for. On a compute-saturated
machine the same trick helps less. The hardware constraint and the algorithm
pull in the same direction.

> 🎥 **Visual:** for the geometric-distribution expectation:
> [Wikipedia: Geometric distribution — expected value](https://en.wikipedia.org/wiki/Geometric_distribution#Expected_value);
> for rejection sampling's picture: the [Wikipedia article's](https://en.wikipedia.org/wiki/Rejection_sampling) acceptance-region diagram;
> 3Blue1Brown's [probability series](https://www.3blue1brown.com/topics/probability) for intuition on distributions.
