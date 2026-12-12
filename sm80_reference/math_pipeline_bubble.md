# 📐 The pipeline bubble — why 2 stages want ≥4 microbatches

Source chapter: [07 · Pipeline parallelism](07-pipeline-parallelism.md)

Pipeline parallelism splits layers into stages; a token's hidden state flows
stage 0 → stage 1 → … A single request leaves most of the machine idle — the
**bubble**. This file derives the bubble fraction with nothing but counting
integers, and shows why this build's configuration choices land where they do.

---

## 1. The setup, drawn as a grid

Let there be $P$ **stages** (here $P = 2$: the two CMP 170HX cards) and $M$
**microbatches** (chunks of the step's token batch, processed
staggered). Draw a grid: rows = stages, columns = time steps. Each cell is
one unit of work. A microbatch must visit stage 0, *then* stage 1, *then*
stage 2… in order — like laundry through a washer then a dryer.

With $P=2$, $M=4$:

```text
time  →    1     2     3     4     5     6     7
stage0:  [m1]  [m2]  [m3]  [m4]   .     .     .
stage1:   .   [m1]  [m2]  [m3]  [m4]   .     .
```

- Total cells that *could* be busy: $P \times (M + P - 1) = 2 \times 5 = 10$.
- Cells that *are* busy: $P \times M = 2 \times 4 = 8$ (each microbatch does
  $P$ units of work, $M$ times).
- Idle cells (the bubble): $P - 1$ at the start (stage 1 waits for m1) plus
  $P - 1$ at the end (stage 0 finishes while stage 1 drains m4) $= 2$.

**Efficiency** = busy ÷ total:

$$\eta = \frac{PM}{P(M + P - 1)} = \frac{M}{M + P - 1}
\qquad\Longrightarrow\qquad
\text{bubble fraction} = \frac{P-1}{M + P - 1}$$

---

## 2. The numbers for this build ($P = 2$)

$$\text{bubble} = \frac{1}{M + 1}$$

| microbatches $M$ | bubble fraction | meaning |
|---|---|---|
| 1 | 50% | half the machine idles — the one-request case |
| 2 | 33% | |
| 4 | 20% | the "≥4" rule of thumb |
| 8 | 11% | diminishing returns |
| 16 | 6% | further splitting costs more in overhead than it saves |

The curve is a **hyperbola** ($y = 1/(x+1)$): the first few microbatches buy
enormously, the rest buy little. That's why the chapter says "with 2 stages
you want ≥4 microbatches to keep the bubble under ~17%" — at $M=4$ it's 20%,
at $M=5$ it's 17%.

> 🎥 **Visual:** the [GPipe paper (arXiv:1811.06965)](https://arxiv.org/abs/1811.06965) Figure 3 is exactly this grid, animated across schedules;
> [Megatron-LM pipeline parallelism docs](https://docs.nvidia.com/megatron-core/developer-guide/latest/api-guide/pipeline_parallel.html) show 1F1B (interleaved) schedules shrinking the same bubble.

---

## 3. Throughput, stated as a formula

If one microbatch takes time $\tau$ per stage, the whole pipeline finishes in
$(M + P - 1)\,\tau$ instead of the ideal $M\tau$. Throughput ratio:

$$\text{speedup vs. perfect parallelism} = \frac{M}{M + P - 1}$$

And note what pipeline parallel is *not*: it does **not** make any single
request faster (latency is unchanged — one token still crosses every stage).
It raises *aggregate* throughput when many requests keep microbatches full.
For this build's interactive single-user case that means: PP=2 is bought for
*capacity* (the model fits), and the bubble is paid mostly when concurrency is
low — one more reason
[speculative decoding](13-speculative-decoding.md) and
[n-gram drafting](patches/0011-mtp-ngram-lookup-frontend.md) matter here:
they keep each step's work fat.

---

## 4. The caveat this build actually lives with

The formula assumes stages take *equal* time. This build's stages must also
agree on **layer counts** (uneven slabs via `VLLM_PP_LAYER_PARTITION`) and on
**step timing** — when rank 0 and rank 1 drift, the effective stage time is
the *slower* rank's, and the imbalance adds directly to every step. That's
exactly what the skew probe
([patch 0013](patches/0013-pp-align-skew-probe.md)) measures: it turns the
"equal $\tau$" assumption into an observed quantity instead of a hope. The
recipe's stage-split table ([BENCHMARKS.md](../recipe/BENCHMARKS.md)) is the
arithmetic of choosing the split so $\tau_0 \approx \tau_1$ given the PLE and
MTP head's extra work on one rank.

---

## 5. Practice problem (do it — it's 2 minutes)

You have $P = 4$ stages and observe a 25% bubble at $M = 8$. Check with the
formula: $\frac{P-1}{M+P-1} = \frac{3}{11} = 27\%$ — close (the small gap is
measurement noise / unequal stages). Now: how many microbatches for ≤10%?
Solve $\frac{3}{M+3} \le 0.1 \Rightarrow M \ge 27$. This is why deep pipelines
in training use *many* microbatches, and why inference (where $M$ is small —
one step's batch!) prefers shallow pipelines like this build's $P=2$.
