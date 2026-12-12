# Patch 0014 — Thinking tags, reasoning field fallback, x-api-key auth

[← patch registry](README.md) · [15 · OpenAI serving](../15-openai-serving.md)
Patch: [`0014-Thinking-tags-reasoning-field-fallback-x-api-key-aut.patch`](../../patches/0014-Thinking-tags-reasoning-field-fallback-x-api-key-aut.patch)
Files: [`chat_completion/serving.py`](../../src/vllm/entrypoints/openai/chat_completion/serving.py), [`serve/middleware/authenticate.py`](../../src/vllm/entrypoints/serve/middleware/authenticate.py), [`renderers/chat_utils/chat_message.py`](../../src/vllm/renderers/chat_utils/chat_message.py).

## What (three independent pieces)

- **A1** `_effective_chat_template_kwargs`: resolve `enable_thinking` from
  inline `<|think_*|>` tags in user/system/developer messages (last tag wins;
  `<|think_off|>`/`<|think_on|>`/effort tags), interact correctly with an
  explicit `enable_thinking` and `reasoning_effort`, normalize string bools
  ("false"/"0"/"off"/"no"), and **skip messages that only wrap tool results**
  (`<tool_response>…`) — tool data can't steer reasoning mode.
- **A2** `parse_chat_message_content`: assistant history reasoning accepted
  from `reasoning`, `reasoning_content`, or `thinking` (string) — the three
  field names major clients use.
- **Auth**: `AuthenticationMiddleware.verify_token` accepts
  `x-api-key: <key>` in addition to `Authorization: Bearer <key>` (same
  sha256 comparison).

## Why

Clients and agents in this deployment speak all three dialects: inline think
tags (Asgard convention), DeepSeek-style `reasoning_content`, Anthropic-style
`thinking` + `x-api-key` (Claude Code & kin). Without A1/A2/auth, those
clients either lose reasoning history or get HTTP 401/400.

## How

See files above; the tag list and precedence rules are in the A1 diff
(`tags = ("<|think_off|>", …, "<|think_extreme|>")`). Consistency with the
[Asgard template](../22-chat-templates.md) is tested by
`asgard/tests/test_a1_consistency.py`.

## sm_80 relevance

None — serving layer.

## Verification

`asgard/tests/test_a1_consistency.py`; manual: request with `x-api-key`,
history carrying `reasoning_content`, message containing a think tag inside a
tool result (must be ignored).

## References

- Chapter: [15 · OpenAI serving §3](../15-openai-serving.md).
- [Anthropic API auth](https://docs.anthropic.com/en/api/errors) — the `x-api-key` convention.
