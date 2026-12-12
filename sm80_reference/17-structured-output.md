# 17 · Structured output — grammars, logit masks, and parsers

[← index](README.md) · prev: [16 · Tool calls](16-tool-calls.md) · next: [18 · Compilation & CUDA graphs](18-compilation-and-cudagraphs.md)

Structured output = **constraining what tokens the model may emit**, so that
the result is guaranteed to parse: JSON matching a schema, a regex, a choice
list, or a tool call. This is the machinery behind `response_format`,
`guided_json`, `tool_choice: "required"` (used by [16](16-tool-calls.md)) and
patch [p0018](patches/0018-mistral-parser-pydantic-warnings.md) (which
silences warnings from a parser's grammar dump).

---

## 1. The idea: a finite automaton riding along with the sampler

A context-free grammar (or simpler: regex/JSON-schema) can be compiled to a
**finite-state machine**. At every generation step the sampler knows the
current state; the FSM says which *token strings* are legal next. vLLM
translates that into a **logit mask**: tokens that would move the FSM outside
the language get their logits set to −∞ before the softmax, so sampling can
never produce them.

```mermaid
flowchart LR
    req["request:<br/>response_format / grammar / tools"] --> comp["compile<br/>JSON Schema / regex / EBNF<br/>→ grammar → FSM"]
    fsm["FSM state<br/>persists per request,<br/>advances per token"] --> mask["per-step<br/>allowed-token mask"]
    logits["raw logits"] --> s["sampler"]
    mask --> s
    s --> tok["sampled token"]
    tok -->|"advance state"| fsm
```

Cost model: the mask itself is O(vocab) per step (cheap, fused into sampling);
the expensive part is *compiling* the grammar (ms-scale, cached across
requests with the same schema) and FSM state transitions per token.

Implementation homes:

| Piece | Path (under [`../src/`](../src/)) |
|---|---|
| Structured-output engine glue | [`vllm/v1/structured_output/`](../src/vllm/v1/structured_output/) |
| Worker-side per-request FSM state | [`vllm/v1/worker/gpu/structured_outputs.py`](../src/vllm/v1/worker/gpu/structured_outputs.py) |
| Backends (xgrammar etc.) | selected via config; see [`vllm/config`](../src/vllm/config/) `guided_decoding_backend` |
| Parser-derived grammars | [`vllm/parser/`](../src/vllm/parser/) — e.g. [`mistral.py`](../src/vllm/parser/mistral.py), [`response_template_grammar.py`](../src/vllm/parser/response_template_grammar.py) |
| Sampling application | [`vllm/v1/sample/`](../src/vllm/v1/sample/) |

> Deep dive: [xgrammar (arXiv:2411.15100)](https://arxiv.org/abs/2411.15100) —
> the adaptive grammar-cache + pushdown-automaton design vLLM's default
> backend is built around · [Outlines papers](https://arxiv.org/abs/2307.09702)
> — the earlier FSM-over-JSON-Schema lineage ·
> [OpenAI structured outputs docs](https://platform.openai.com/docs/guides/structured-outputs).

## 2. What gets constrained here

- **`response_format={"type":"json_schema", ...}`** — full schema conformance.
- **`response_format={"type":"json_object"}`** — *some* valid JSON.
- **Grammar / regex / ebnf** via the `guided_*` request fields (or
  `--structured-outputs-config`).
- **Tool calls**: two strategies coexist —
  1. *parser-only* (default for most models): generate freely, parse the
     call with [`Qwen4Parser`](../src/vllm/parser/qwen4.py) ([16 §4](16-tool-calls.md#4-layer-3--the-tool-parser-turns-tokens-into-tool_calls));
  2. *grammar-constrained*: the grammar permits exactly the model's tool-call
     syntax, so malformed calls are impossible. The Mistral-family parser
     builds exactly this grammar from `request.tools` + history — which is
     where p0018's warning spam came from.

## 3. Patch 0018 in context

When a parser derives a grammar from the request, it dumps messages/tools via
`request.model_dump(...)`. Post-rendering, assistant `tool_calls` are lists
and arguments are dicts — no longer matching the *request* schema — so
pydantic emitted a warning per message-union member per assistant message.
Fix: `warnings=False` on the dump
([`vllm/parser/mistral.py`](../src/vllm/parser/mistral.py)); data unchanged.
Read the full patch: [p0018](patches/0018-mistral-parser-pydantic-warnings.md).

The general lesson: **grammar construction sees the rendered request, not the
wire request** — schemas for dumping must match the rendered types.

## 4. Interaction with everything else in this build

- **Speculative decoding** ([13](13-speculative-decoding.md)): constrained
  decoding must accept/reject draft tokens *under the constraint* — a draft
  token illegal per the FSM is rejected and the FSM's own choice is sampled.
  vLLM threads the FSM through the rejection sampler.
- **Prefix caching** ([11](11-kv-cache-and-caching.md)): grammar state is
  per-request; cached *KV* is still reusable (the constraint applies to
  future tokens only), so agents with fixed schemas keep prefix hits.
- **CUDA graphs** ([18](18-compilation-and-cudagraphs.md)): the mask is
  applied in the sampling kernel outside the model graph, so graph replays
  are unaffected by per-request grammars.
- **sm_80**: none of this is hardware-sensitive — it's sampler-side work.

## 5. Minimal example

```bash
curl -s http://127.0.0.1:8008/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen38",
  "messages": [{"role":"user","content":"List 3 planets as JSON: {\"planets\": [string]}"}],
  "response_format": {"type": "json_schema", "json_schema": {
      "name": "planets", "strict": true,
      "schema": {"type":"object","properties":{"planets":{"type":"array","items":{"type":"string"}}},"required":["planets"],"additionalProperties":false}}}}'
```

The response is guaranteed to match the schema — not "usually", *guaranteed*,
because the sampler physically cannot emit an illegal token.

### Web references

- [xgrammar paper (arXiv:2411.15100)](https://arxiv.org/abs/2411.15100) · [repo](https://github.com/mlc-ai/xgrammar).
- [Outlines (arXiv:2307.09702)](https://arxiv.org/abs/2307.09702) · [repo/docs](https://outlines-dev.github.io/outlines/).
- [vLLM structured outputs docs](https://docs.vllm.ai/en/latest/features/structured_outputs.html).
- [JSON Schema: strict mode considerations](https://json-schema.org/understanding-json-schema/) — why "strict" subsets exist (finite FSM-ability).
- [Finite-state machine basics](https://colin-rigotty.github.io/doc/cs/course-notes/automata/automata.html) — background if FSM/logit-mask coupling is new.
