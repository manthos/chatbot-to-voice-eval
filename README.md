# chatbot-to-voice-eval

An offline command-line tool that checks saved chatbot or text-agent answers
for speakability, before the agent becomes a voice agent. It reads a JSONL log
and (planned) produces scores, a report and a suggested voice-prompt addendum.
It does no audio work and never calls a live agent.

Status: early scaffold. The log schema, metric plugin interface, registry and
vendored judge-prompt templates exist. No metrics are built yet.

## Quick start

```bash
uv sync
uv run speakeval validate examples/sample.jsonl
uv run pytest
uv run ruff check .
```

## Log format

One JSON message per line: `conversation_id`, `role` (`user` or `assistant`),
`text`; optional `timestamp`, `language`, `elements`. See `examples/sample.jsonl`.

## Licence

Apache-2.0. Two judge prompts are vendored from ServiceNow/eva (MIT); see
`THIRD_PARTY_NOTICES`. This project is independent and not endorsed by
ServiceNow.
