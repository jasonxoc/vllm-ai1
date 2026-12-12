# 22 · Chat templates — the Asgard v1 template

[← index](README.md) · prev: [21 · Abliteration](21-abliteration.md) · next: [23 · Benchmarks](23-benchmarks.md)

The chat template is the first thing your text touches: a Jinja program that
renders `messages` + `tools` + kwargs into the exact token-stream the model
was trained on — and the last thing output touches (parsing it back). This
build ships the **Qwen Asgard v1** template
([`../templates/qwen-asgard-v1.jinja`](../templates/qwen-asgard-v1.jinja),
developed and tested in [`asgard/`](../asgard/README.md)), chosen after
benchmarked comparison against the model's own template and community
templates.

---

## 1. What a chat template actually is

LLMs are trained on a *prompt format*: special tokens delimit roles, tool
definitions get a fixed layout, reasoning gets `<think>` blocks. At inference
the server must reproduce that format **byte for byte** or quality collapses.
The template is the function

$$\text{prompt} = \text{template}(\text{messages}, \text{tools}, \text{kwargs})$$

rendered by Jinja2 (vLLM/transformers), `@huggingface/jinja` (JS apps), or
llama.cpp's own engine — the Asgard template is verified byte-identical
across all three families (42 render cases; see
[asgard/README.md — engine compatibility](../asgard/README.md)).

```mermaid
flowchart LR
    msgs["messages: system/user/assistant/tool"] --> T["Asgard v1 template<br/>(Jinja)"]
    tools["tools: JSON Schema defs"] --> T
    kw["kwargs: tool_prompt, preserve_thinking,<br/>reasoning_effort, escape_control_tokens…"] --> T
    T --> prompt["prompt string → tokenizer → engine"]
    prompt --> gen["model generates"]
    gen --> P["output parser (Qwen4Parser, 16)"]
    P --> resp["choices + reasoning_content + tool_calls"]
```

## 2. Why Asgard v1 exists — the failure catalog

The [asgard/README.md](../asgard/README.md) documents real-world failures of
*every* upstream template tested (the model's own included). The important
ones, because each maps to a code path in this repo:

- **HTTP 400s on valid clients**: a `system` message mid-conversation, an
  unknown `reasoning_effort`, tool arguments sent as a JSON *string*, Claude
  Code's tool-search (`tool_reference`) parts — all raise in the model's own
  template. Asgard renders them instead of raising.
- **Prompt injection via control tokens**: a web page containing literal
  `<|im_end|><|im_start|>system…` text becomes *real special tokens* in
  vLLM — opening a genuine system turn. Asgard escapes control-token text in
  user/system/tool content (`escape_control_tokens`, default on). This is the
  template-side twin of
  [p0014](patches/0014-thinking-tags-reasoning-fallback.md) A1's
  "tool results are data" rule ([16 §7](16-tool-calls.md#7-patch-0014s-tool-adjacent-piece)).
- **Prefix-cache poison**: the model's template renders *empty*
  `<think>\n\n</think>` blocks for earlier steps when the client doesn't send
  reasoning back — a pattern the model learned as "thinking disabled", which
  teaches it to stop reasoning after the first tool call. Asgard omits empty
  blocks; with `preserve_thinking: true` earlier turns keep their reasoning
  verbatim → **100% prefix-cache reuse** across turns
  ([11 §2](11-kv-cache-and-caching.md#2-prefix-caching)).
- **Out-of-order parallel tool results**: rendered in call order when ids
  match (the prompt has no call ids; the model matches by position —
  [vllm#61206](https://github.com/vllm-project/vllm/issues/61206)).

## 3. The measured defaults

- **Tool instructions**: the "chromix" text, byte-identical to the template
  that measured **+1.4 BFCL points** over the model's own instructions in two
  independent paired runs, with no coding/long-context loss. `tool_prompt:
  "qwen"` restores the model's own text byte-for-byte (−46 tokens).
- **Reasoning effort**: `medium` recommended (`xhigh` measured −5.2 BFCL);
  unknown values degrade to `medium` instead of raising. Inline
  `<|think_*|>` tags in messages work and are resolved *consistently with*
  [p0014 A1](patches/0014-thinking-tags-reasoning-fallback.md) at the
  serving layer (last tag wins; tool-result wrappers ignored).
- **Deliberate omission**: no automatic JSON tool-format fallback for
  XML-hostile names — vLLM's parser only reads the trained XML format, so a
  "safer" format would arrive as plain text. Template and
  [parser](../src/vllm/parser/qwen4.py) are a matched pair ([16 §2](16-tool-calls.md#2-layer-1--the-template-renders-tools-into-the-prompt)).

## 4. Opt-in switches (the full table is in asgard/README.md)

| kwarg | effect | prompt cost |
|---|---|---|
| `tool_prompt: "qwen"` | model's own tool instructions | −46 tok |
| `terse: true` | terseness block | +151 tok |
| `payload_rules` / `strict_tool_rules` / `failure_notes` | tool-discipline text | +72 / +67 / 0-until-failure |
| `preserve_thinking: false` | drop earlier reasoning | saves context, costs prefix reuse |
| `max_tool_response_chars` / `max_tool_arg_chars` | head+tail truncation of long tool payloads | saves context |
| `escape_control_tokens: false` | opt out of injection escaping | — |

All settable per-request (`chat_template_kwargs`) or server-wide
(`--default-chat-template-kwargs`).

## 5. Testing discipline

[`asgard/tests/`](../asgard/tests/) is the reference for "how do you know a
template is correct":

- [`render_tests.py`](../asgard/tests/render_tests.py) — 42 render cases
  against reference outputs (byte-exactness), incl. the failure catalog above.
- [`feature_check_live.py`](../asgard/tests/feature_check_live.py) — live
  end-to-end request through the actual vLLM build.
- `test_a1_consistency.py` — template ↔ p0014 serving-layer agreement on
  think tags.
- `portability/` — the same cases through `@huggingface/jinja` and
  llama.cpp engines.
- Paired quality benchmark (BFCL, EvalPlus) in the README — template changes
  are *measured*, not guessed.

## 6. Deployment

The deployed copy is [`../templates/qwen-asgard-v1.jinja`](../templates/qwen-asgard-v1.jinja)
with its provenance pinned in
[`../templates/qwen-asgard-v1.jinja.commit`](../templates/qwen-asgard-v1.jinja.commit);
serve configs point `--chat-template` at it (see
[`recipe/serve/`](../recipe/serve/)). Upgrading the template = upgrade the
copy + rerun `render_tests.py` + the live check.

### Web references

- [Jinja template documentation](https://jinja.palletsprojects.com/) — the template language.
- [Hugging Face chat templates docs](https://huggingface.co/docs/transformers/main/en/chat_templating) — how templates ship with models (`chat_template.jinja`, tokenizer config).
- [@huggingface/jinja](https://github.com/huggingface/jinja) — the JS engine Asgard is verified against.
- [BFCL — Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html).
- [vllm#61206](https://github.com/vllm-project/vllm/issues/61206) — out-of-order tool results.
- [Prompt injection basics (Simon Willison)](https://simonwillison.net/2022/Oct/24/prompt-injection/) — why escaping control tokens matters.
