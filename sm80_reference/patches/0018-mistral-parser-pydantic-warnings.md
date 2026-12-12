# Patch 0018 — Mistral parser: silence Pydantic serializer warnings on the grammar dump

[← patch registry](README.md) · [17 · Structured output](../17-structured-output.md)
Patch: [`0018-Mistral-parser-silence-Pydantic-serializer-warnings-.patch`](../../patches/0018-Mistral-parser-silence-Pydantic-serializer-warnings-.patch)
File: [`vllm/parser/mistral.py`](../../src/vllm/parser/mistral.py) (+6 lines).

## What

`request.model_dump(...)` in the tool-call grammar builder now passes
`warnings=False`.

## Why

Building the tool-call grammar dumps the request's messages and tools. By
then the chat renderer has turned assistant tool-call arguments into dicts and
`tool_calls` into lists — which no longer match the request's pydantic schema,
so pydantic warns **once per message-union member for every assistant message
in the history**: hundreds of journal lines per request in agent sessions.
The dumped *data* was always correct; only the warnings were noise.

## How

```python
**request.model_dump(
    include={"messages", "tools", "tool_choice", "parallel_tool_calls"},
    exclude_none=True,
    warnings=False,
)
```

## sm_80 relevance

None — log hygiene. Matters operationally: journal spam buries real signals
(e.g. the [p0013](0013-pp-align-skew-probe.md) probe output) on busy boxes.

## Verification

Agent-session request with tool history: grammar still builds identically;
journal clean.

## References

- Chapter: [17 · Structured output §3](../17-structured-output.md) · [16 · Tool calls §6](../16-tool-calls.md).
- [Pydantic `model_dump(warnings=...)`](https://docs.pydantic.dev/2/concepts/serialization/#serializing-with-warnings).
