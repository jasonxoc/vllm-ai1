# 21 · Refusal abliteration (patch 0008)

[← index](README.md) · prev: [20 · sm_80 thin GEMM](20-sm80-thin-gemm.md) · next: [22 · Chat templates](22-chat-templates.md)

Patch [p0008](patches/0008-abliteration.md) adds
[`abliteration.py`](../src/vllm/models/qwen4_exp/nvidia/abliteration.py) —
a runtime switch (`QWEN38_ABLITERATION`) that projects a learned
"refusal direction" out of every residual-stream write, so the served model
stops refusing. It is behavior-changing, opt-in, and mathematically clean
enough to be worth understanding exactly.

---

## 1. What abliteration is

**Abliteration** (the community name for activation-direction ablation) comes
from Arditi et al., ["Refusal in Language Models Is Mediated by a Single
Direction"](https://arxiv.org/abs/2406.11717): across a model's layers, the
difference between activation means on *refusal* vs *compliance* prompts
concentrates into **one direction $r$ in activation space**. Removing the
component of activations along $r$ suppresses refusal behavior — cheaply and
without retraining.

The recipe:

$$r \leftarrow \frac{\mu_{\text{refuse}} - \mu_{\text{comply}}}{\lVert \mu_{\text{refuse}} - \mu_{\text{comply}} \rVert}$$

computed offline from contrastive prompt pairs; shipped here as a
`refusal_direction` vector (JSON or safetensors) of length `hidden_size`.
The [iiusi0n lineage](../iiusi0n/README.md) explains the provenance:
Qwen (official) → OrcaRouter's abliterated fine-tune → AutoRound quantization;
this patch ports the direction from the Apache-2.0
`orcarouter/Qwen3.8-Flash-Next-Uncensored` release rather than retraining
anything.

## 2. How the patch applies it — activation-space, not weight-space

For a unit direction $r$, every residual-stream write $x$ becomes

$$x \leftarrow x - r\,(r^\top x)$$

i.e. the orthogonal projection $x \mapsto (I - rr^\top)x$. The patch applies
this to: attention block outputs (`o_proj`), linear-attention (GDN) outputs
(`linear_attn.out_proj`), the **MoE block output** (routed + shared experts'
`down_proj` sums), the **PLE value projection**, and the **text token
embeddings** — because [08 §3](08-qwen4-exp-model.md#3-mixture-of-experts)
showed this model writes to the residual stream from *many* places
(hyperconnections + PLE + MTP all write), and missing one writer leaks the
direction back in. For a single direction, projecting activations at runtime
is **exactly equal** to the static weight edit $W' = W - r (r^\top W)$ on
each writer — the patch notes this equivalence; weights on disk stay
untouched, so the same checkpoint serves both modes.

> 📐 **Full math walkthrough:** [math_abliteration_projection.md](math_abliteration_projection.md) — the projection formula derived in three lines from the dot product, the orthogonality verification, the associativity proof of the weight-edit equivalence, and what a single direction can and cannot remove.

```mermaid
flowchart LR
    env["QWEN38_ABLITERATION=orcarouter<br/>→ /srv/models/vllm/abliteration/orcarouter.json"] --> load["load_direction():<br/>validate length == hidden_size,<br/>normalize to unit r (fp32 CPU)"]
    load --> hooks["project(r): x ← x − r(r·x)"]
    hooks --> w1["o_proj / out_proj outputs"]
    hooks --> w2["MoE expert sum"]
    hooks --> w3["PLE value_proj"]
    hooks --> w4["embed_tokens rows"]
    hooks --> w5["MTP embedding path"]
```

Wiring points in the model
([`model.py`](../src/vllm/models/qwen4_exp/nvidia/model.py),
[`mtp.py`](../src/vllm/models/qwen4_exp/nvidia/mtp.py),
[`ple_layer.py`](../src/vllm/models/qwen4_exp/nvidia/ple_layer.py)): each
writer checks `abliteration.project(...)`; when the env is unset or `0`,
`direction_path()` returns `None`, nothing loads, and the projection is a
no-op — zero cost when off.

## 3. sm_80 / performance notes

The projection is one rank-1 update per writer: $O(d)$ elementwise work per
token per write point — utterly negligible against the GEMMs. No kernel
concerns on Ampere; it rides along inside torch.compile'd regions as
subtractions/mults.

## 4. Using it

```bash
QWEN38_ABLITERATION=orcarouter   # named builtin under /srv/models/vllm/abliteration
QWEN38_ABLITERATION=/path/dir.json  # or an explicit path (.json or .safetensors)
QWEN38_ABLITERATION=0            # off (default)
```

Caveats worth internalizing (they apply to *all* abliteration, this patch
included): the direction is dataset- and base-model-specific; removing it
weakens whatever "refusal" was correlated with — including safety-relevant
behavior — and doesn't guarantee the behavior is gone (steering vectors are
correlational, not causal in a strict sense). See the Arditi paper's
limitations section and the broader
[representation-engineering literature](https://arxiv.org/abs/2310.01405) — the general activation-steering framing — and the [EleutherAI steering reading list](https://www.eleuther.ai/research/steering-llms/).

### Web references

- [Refusal in LMs Is Mediated by a Single Direction (arXiv:2406.11717)](https://arxiv.org/abs/2406.11717) — the method, exactly as implemented here.
- [OrcaRouter Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored) — the Apache-2.0 release the direction is taken from (per the patch header).
- [Representation Engineering / RepE (arXiv:2310.01405)](https://arxiv.org/abs/2310.01405) — the general activation-steering framing abliteration belongs to.
- [Projections: $I - rr^\top$ (3Blue1Brown / linear algebra refresher)](https://en.wikipedia.org/wiki/Projection_(linear_algebra)) — the one-line math behind the whole feature.
