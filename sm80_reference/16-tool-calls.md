# 16 · Tool calls — from JSON schema to the `tool_calls` field and back

[← index](README.md) · prev: [15 · OpenAI serving API](15-openai-serving.md) · next: [17 · Structured output](17-structured-output.md)

A "tool call" is the contract that turns a language model's text into a
*function invocation*: the client sends tool definitions (JSON Schema), the
model emits a structured call, vLLM parses it into the API's `tool_calls`
field, the client runs the function and sends the result back as a `tool`-role
message. This chapter follows one tool call through **every layer** —
template, sampler, parser, API — and covers the two patches that touch it:
[p0014](patches/0014-thinking-tags-reasoning-fallback.md) (thinking tags
interacting with tool results) and
[p0018](patches/0018-mistral-parser-pydantic-warnings.md) (parser grammar
dump noise).

---

## 1. The whole loop

```mermaid
sequenceDiagram
    participant U as user/app
    participant C as client (agent framework)
    participant A as vLLM API
    participant T as chat template (Asgard)
    participant E as engine
    participant P as tool parser (Qwen4Parser)

    U->>C: "what's the weather in Paris?"
    C->>A: chat.completions(create, tools=[get_weather schema])
    A->>T: render: system + tools description + user msg
    T->>E: prompt tokens (+ optional tool grammar, see 17)
    E->>P: model emits a tool-call block with name + JSON arguments
    P->>P: streaming delta parser: detect call, extract name + arguments JSON
    P-->>A: delta.tool_calls = [{index:0, function:{name, arguments…}}]
    A-->>C: SSE: finish_reason = "tool_calls"
    C->>U: (agent runs get_weather("Paris"))
    C->>A: history + {role:"tool", tool_call_id, content:"12°C"}
    A->>T: render tool result into prompt
    T->>E: continue
    E-->>A: "It's 12°C in Paris."
    A-->>C: finish_reason = "stop"
```

## 2. Layer 1 — the template renders tools into the prompt

How a tool call is *shaped* is 100% the chat template's job. The Asgard v1
template ([`../templates/qwen-asgard-v1.jinja`](../templates/qwen-asgard-v1.jinja),
developed in [`asgard/`](../asgard/README.md)) renders tool definitions with
the "chromix" instruction style that measured **+1.4 BFCL points** over the
model's default, while keeping the model's own prompt format byte-for-byte
when `tool_prompt: "qwen"` is set. The rendered call format is what the parser
must later recognize — **template and parser are a matched pair**.

The template also handles the *return* path: `role: "tool"` messages render as
tool-response blocks — exactly the block
[p0014](patches/0014-thinking-tags-reasoning-fallback.md) treats as inert
*data* when scanning history for thinking tags (see §7).

## 3. Layer 2 — generation, optionally grammar-constrained

Without constraints the model *may* emit malformed JSON. With
`tool_choice: "required"` (or guided-decoding settings generally), vLLM can
attach a **context-free grammar** that only permits well-formed tool calls —
the logit-mask machinery of [17](17-structured-output.md). The Mistral-family
parser even *derives* its grammar from the request's tools
([`vllm/parser/mistral.py`](../src/vllm/parser/mistral.py); see p0018 below).

## 4. Layer 3 — the tool parser turns tokens into `tool_calls`

Parsing is streaming and incremental: as tokens arrive, a parser extracts
complete calls. The registry is
[`vllm/parser/parser_manager.py`](../src/vllm/parser/parser_manager.py)
(`ParserManager.get_tool_parser` / `get_reasoning_parser` / `get_parser`),
with per-model parsers in [`vllm/parser/`](../src/vllm/parser/) — for this
model family, [`qwen4.py`](../src/vllm/parser/qwen4.py) (`Qwen4Parser`,
extending `Qwen3Parser`; shared base machinery in
[`response_template.py`](../src/vllm/parser/response_template.py)). Its
docstring states the correctness rule it enforces:

> Like the checkpoint's `parse_assistant_response_ids`, a tool call opens only
> on the `<tool_call>` control token, so ordinary text spelling a call (e.g.
> inside code or quoted material) is not mistaken for an invocation —
> Qwen3's bare `` fallback is dropped outside a tool-call block.

That sentence is the whole game for agent reliability: a model *quoting* a
tool-call example in prose must not trigger a call. Control-token-gated
parsing mirrors the training format — inference parsing must match training
format exactly.

The parser emits deltas the serving layer assembles into `tool_calls` entries:
`{index, id, function: {name, arguments}}`, with `arguments` accumulated as a
JSON *string* (streamed incrementally, so clients can render partial calls).

## 5. Layer 4 — finish reason and the client contract

When a complete call is parsed, generation stops at the call's end token and
the response carries `finish_reason: "tool_calls"`. The client executes the
function and appends:

```json
{"role": "tool", "tool_call_id": "call_abc", "content": "12°C, light rain"}
```

The template renders that back into the prompt, and the whole prior
transcript's KV re-enters the [prefix cache](11-kv-cache-and-caching.md#2-prefix-caching)
— so multi-turn agent loops only pay prefill for the new delta after turn 1.

## 6. Patch 0018 — parser grammar-dump noise (Mistral family)

`MistralParser` builds a tool-call grammar by dumping the request's messages
and tools through pydantic. By that point the *renderer* has normalized
assistant `tool_calls` into lists and arguments into dicts, which no longer
match the request schema — pydantic then warns **once per message-union
member, per assistant message**: hundreds of journal lines per request in
agent sessions. The dumped data was always correct; the fix
([`vllm/parser/mistral.py`](../src/vllm/parser/mistral.py)):

```python
**request.model_dump(
    include={"messages", "tools", "tool_choice", "parallel_tool_calls"},
    exclude_none=True,
    warnings=False,   # ← p0018: rendered history ≠ request schema, by design
)
```

Lesson for parser authors: the request object changes meaning as it passes
through rendering; grammar builders must treat the *rendered* view as the
source of truth.

## 7. Patch 0014's tool-adjacent piece

A1's rule — a user message consisting *solely* of a tool-response wrapper is
data, not directive — prevents a tool result containing a think-tag string
from flipping the reasoning mode of the conversation
([`chat_completion/serving.py`](../src/vllm/entrypoints/openai/chat_completion/serving.py)).
Together with the Asgard template's injection fixes, this is the serving-side
half of "web page text must not become control tokens"
([asgard/README.md](../asgard/README.md)).

## 8. Reading list in code

1. [`vllm/parser/qwen4.py`](../src/vllm/parser/qwen4.py) — the actual call-extraction logic for this model.
2. [`vllm/parser/abstract_parser.py`](../src/vllm/parser/abstract_parser.py) — the parser interface and streaming-delta API.
3. [`../templates/qwen-asgard-v1.jinja`](../templates/qwen-asgard-v1.jinja) — search for the tools section; [asgard/tests/](../asgard/tests/) asserts render/parse round-trips.
4. [`vllm/entrypoints/openai/responses/`](../src/vllm/entrypoints/openai/responses/) — the Responses API's tool-call representation, if your client uses it.

### Web references

- [OpenAI: Function calling guide](https://platform.openai.com/docs/guides/function-calling) — the client-side contract vLLM implements.
- [BFCL: Berkeley Function-Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) — the benchmark the Asgard template tuned against.
- [Anthropic: Tool use](https://docs.anthropic.com/en/docs/build-with-claude/tool-use) — alternate tool-call framing (relevant since p0014 accepts Anthropic clients).
- [vLLM: tool calling docs](https://docs.vllm.ai/en/latest/features/tool_calling.html) — upstream parser-selection mechanics.
- [JSON Schema specification](https://json-schema.org/specification) — what tool `parameters` actually are.
