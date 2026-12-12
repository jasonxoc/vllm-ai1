# 15 · OpenAI serving API — endpoints, auth, thinking tags

[← index](README.md) · prev: [14 · Scheduling](14-scheduling.md) · next: [16 · Tool calls](16-tool-calls.md)

Everything above the engine: the HTTP server, the OpenAI-compatible request
schemas, the auth middleware, and patch
[p0014](patches/0014-thinking-tags-reasoning-fallback.md) (thinking-tag
resolution, reasoning-field fallback, `x-api-key` auth). Tool calls and
structured output get their own chapters
([16](16-tool-calls.md), [17](17-structured-output.md)); chat templating gets
[22](22-chat-templates.md).

---

## 1. Server layout

| Piece | Path (under [`../src/`](../src/)) |
|---|---|
| App factory / routes | [`vllm/entrypoints/openai/api_server.py`](../src/vllm/entrypoints/openai/api_server.py) |
| Auth middleware | [`vllm/entrypoints/serve/middleware/authenticate.py`](../src/vllm/entrypoints/serve/middleware/authenticate.py) (patched by p0014) |
| Chat completions handler | [`vllm/entrypoints/openai/chat_completion/`](../src/vllm/entrypoints/openai/chat_completion/) (`serving.py`: `OpenAIServingChat`) |
| Completions (raw prompt) | [`vllm/entrypoints/openai/completion/`](../src/vllm/entrypoints/openai/completion/) |
| Responses API | [`vllm/entrypoints/openai/responses/`](../src/vllm/entrypoints/openai/responses/) |
| Request/response schemas | [`vllm/entrypoints/openai/protocol.py` territory](../src/vllm/entrypoints/openai/) (pydantic models) |
| Chat rendering / parser plumbing | [`vllm/renderers/`](../src/vllm/renderers/), [`vllm/parser/`](../src/vllm/parser/) |
| Anthropic-compatible API | [`vllm/entrypoints/anthropic/`](../src/vllm/entrypoints/anthropic/) |
| Launch (`vllm serve`) | [`vllm/entrypoints/cli/`](../src/vllm/entrypoints/cli/) + [`vllm/entrypoints/launchers/`](../src/vllm/entrypoints/launchers/) |

The served model's identity: `--served-model-name` maps to whatever the
client asks for; `/v1/models` lists it. The production profile is
[`recipe/serve/awq-pp2.env`](../recipe/serve/awq-pp2.env) →
[`serve.sh`](../recipe/serve/serve.sh) (patched locally by
[`local/recipe-local.patch`](../local/recipe-local.patch)).

## 2. Request lifecycle (HTTP level)

```mermaid
sequenceDiagram
    participant C as client
    participant M as auth middleware
    participant H as OpenAIServingChat
    participant R as renderer (Jinja template)
    participant E as engine (see 02)

    C->>M: POST /v1/chat/completions<br/>Authorization: Bearer … or x-api-key: …
    M->>M: sha256(key) == configured? (p0014 accepts both header styles)
    M->>H: authorized
    H->>H: validate into ChatCompletionRequest (pydantic)
    H->>R: messages, tools, chat_template_kwargs
    R->>R: render prompt; resolve enable_thinking (p0014 A1);<br/>attach tool grammar if tools present (17)
    R->>E: tokenized prompt + sampling params
    E-->>H: token stream
    H-->>C: SSE chunks / final JSON
```

Streaming (`stream: true`) emits `data: {...}\n\n` events per token delta;
the final event carries `finish_reason` (`stop`, `tool_calls`, `length`) and
usage. Non-streaming waits for EOS. Aborted client connections propagate
cancels into the engine (request removal).

## 3. Patch 0014 — three serving-layer behaviors

### A1 · `enable_thinking` resolution from inline tags

Reasoning models take a `chat_template_kwargs: {enable_thinking: bool}` knob;
clients (and this build's own agents) instead *say it in the message*: a
`<|think_off|>` / `<|think_on|>` / `<|think_medium|>` … tag anywhere in user/
system/developer content. The patch resolves, in
[`chat_completion/serving.py::_effective_chat_template_kwargs`](../src/vllm/entrypoints/openai/chat_completion/serving.py):

- scan messages in order; **conversation order wins** (last tag decides);
- `<|think_off|>` → off, `<|think_on|>` → on, an effort tag
  (`<|think_low|>`…`<|think_ultracode|>`) keeps thinking on;
- user messages that *only wrap a tool result* (`<tool_response>…`) are data,
  not instructions — skipped (prompt-injection hygiene, matching the
  [Asgard template's](../asgard/README.md) injection fixes);
- no tag: `reasoning_effort: none/off` means off;
- string booleans (`"false"`, `"0"`, `"off"`, `"no"`) normalize to real bools.

### A2 · reasoning-field fallback in history

Clients disagree on the field name for assistant reasoning in history:
`reasoning`, `reasoning_content` (DeepSeek/vLLM style), `thinking` (Anthropic
style). [`chat_message.py::parse_chat_message_content`](../src/vllm/renderers/chat_utils/chat_message.py)
now falls back across all three, so replaying a conversation from any major
client doesn't lose the reasoning turns (or crash the template).

### Auth · `x-api-key`

[`authenticate.py`](../src/vllm/entrypoints/serve/middleware/authenticate.py)
accepts `Authorization: Bearer <key>` **or** Anthropic-style `x-api-key:
<key>`; the key is compared as sha256 either way. Why: Anthropic-SDK clients
(Claude Code and kin) send `x-api-key` natively, and this build serves those
clients directly.

## 4. Sampling parameters, briefly

`temperature`, `top_p`, `top_k`, `min_p`, `presence/frequency/repetition
penalty`, `max_tokens`, `stop`, `logprobs`, `seed`, `guided_*` (structured
output — [17](17-structured-output.md)). These travel from the HTTP schema
into `SamplingParams` and are applied in
[`vllm/v1/sample/`](../src/vllm/v1/sample/) on-GPU. Penalties need the token
history (another reason the KV/token state stays per-request).

## 5. Health, metrics, ops endpoints

- `GET /health` — liveness (used by [recipe/serve/run.sh](../recipe/serve/run.sh)).
- `GET /metrics` — Prometheus: queue depth, KV-cache usage, prefix-cache hit
  rate, spec-decode acceptance ([`vllm/v1/metrics/`](../src/vllm/v1/metrics/)).
- The [p0013](patches/0013-pp-align-skew-probe.md) probe logs complement these
  with per-rank step alignment.

## 6. Example: a full request/response

```bash
curl -s http://127.0.0.1:8008/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "x-api-key: $VLLM_API_KEY" \
  -d '{
    "model": "qwen38",
    "messages": [
      {"role": "system", "content": "You are a precise assistant."},
      {"role": "user", "content": "<|think_low|>Why is the sky blue?"}
    ],
    "chat_template_kwargs": {"tool_prompt": "chromix"},
    "max_tokens": 512
  }'
```

- `x-api-key` → accepted by p0014's middleware.
- `<|think_low|>` → p0014 sets `enable_thinking=true` with low effort; the
  template renders the thinking preamble; reasoning comes back in
  `reasoning_content`.
- Tool calls in the response → [16](16-tool-calls.md).

### Web references

- [OpenAI Chat Completions API reference](https://platform.openai.com/docs/api-reference/chat) — the schema vLLM mirrors.
- [OpenAI streaming (SSE) explanation](https://platform.openai.com/docs/api-reference/streaming).
- [Anthropic API — `x-api-key` auth](https://docs.anthropic.com/en/api/errors) — the header style p0014 accepts.
- [vLLM OpenAI-compatible server docs](https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html).
- [Prompt injection via chat history (Simon Willison's "lethal trifecta")](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/) — context for treating tool-result text as data (A1's `<tool_response>` skip).
