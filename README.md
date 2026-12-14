# chatbot-to-voice-eval

An offline command-line tool that checks saved chatbot or text-agent answers
for speakability, before the agent becomes a voice agent. It reads a JSONL log
and produces per-turn scores, a report and suggested voice-prompt lines.
It does no audio work and never calls a live agent. It calls a model only when you
pass `--judge` (see below).

Status: rule metrics (markup, URLs and codes, lists and tables, visual
references, rich elements, numbers and dates, spoken duration) and one
simulation metric (`interruption_robustness`) are built, with an optional
wrong-takeaway judge for cuts the rules cannot decide. The LLM judge metrics
and `compare` are not built yet. Scores are diagnostic and not validated
against human listeners.

## Quick start

```bash
uv sync
uv run speakeval validate examples/sample.jsonl
uv run speakeval run examples/sample.jsonl
uv run speakeval run examples/sample.jsonl --config run.toml --out reports/run.json
uv run pytest
uv run ruff check .
```

`run` prints a summary and exits 0 when the share of flagged turns is within
the limit (default 25%), 1 when it is above, and 2 on bad input. A turn is
flagged when any metric scores below its threshold (default 0.75). `--out`
writes the full JSON report: every metric result with evidence offsets, the
distributions, the worst turns and the suggested voice-prompt lines. All
config keys are listed in `src/speakability_eval/config.py`.

## Interruption robustness ("key facts first")

`interruption_robustness` asks what a listener takes away if they cut the
voice off at a plausible point. It finds key facts by rules: the direct
answer, matched to the question type (yes/no, number, date, name), plus
actions, conditions, warnings, negations and follow-up questions. When no
direct answer can be identified, it says so rather than guessing. It then
cuts the answer at sentence ends, clause boundaries, list items, the first
number or conclusion marker, and after 2, 4, 6 and 10 seconds of estimated
speech. At each cut the listener hears the text up to the cut, plus the
words spoken during a stop lag (0.8 s by default). Each cut gets a key-fact
coverage figure and a status of safe, risky or undetermined. Risks are:

- a yes or no heard before its condition
- a number heard without its unit or qualifier
- an action heard without its warning
- a negation or reversal not yet heard

Cut points, seconds, word-boundary cuts and the lag can be set under
`[interruption_robustness]` in the config.

A heard yes or no is never marked safe while a later condition, negation or
reversal has not been heard: the cut is risky when a rule decides it and
undetermined otherwise.

### Judges (`--judge`, off by default)

`speakeval run FILE.jsonl --judge` also uses a language model, in three ways:

- **`conciseness_judge`** and **`speakability_judge`** are metrics that use the two
  vendored ServiceNow/eva prompts unchanged. One conversation goes in per call (split
  when it does not fit the model's context window) and ratings are matched back to
  turns by `turn_id`. A turn with a missing or invalid rating stays unscored and is
  counted. Speakability 0 or 1 scores 0 or 1; conciseness 1, 2, 3 scores 0, 0.5, 1 and
  only rating 1 flags a turn.
- The **wrong-takeaway judge** asks about the undetermined cuts of
  `interruption_robustness` only. It sees the user question, what the listener heard
  and the full answer, and returns whether the heard part is misleading, how severe that
  is and a one-line reason.

Two flagged shares are reported: without judges (rules and simulation only,
deterministic and comparable across runs) and with judges. The exit code uses the one
without judges unless the config sets `judges_decide_exit = true` under `[run]`.
`[judge] max_turns` judges only a seeded sample of turns and the report says how many
were judged. Failed calls are counted by reason (timeout, HTTP status, parse error).

The endpoint is any OpenAI-compatible chat API, set under `[llm]` in the config.
The default is a local Ollama server with `qwen3:4b-instruct` (plain `qwen3:4b` always
thinks):

```toml
[llm]
base_url = "http://localhost:11434/v1"
model = "qwen3:4b-instruct"
api_key_env = "MY_API_KEY"   # name of an environment variable; the key never goes in a file
reasoning_effort = "none"
max_calls = 200
context_tokens = 4096        # the server's context window; see below
```

**Raise Ollama's context size.** The conciseness prompt alone is roughly 2,500 to 3,000
tokens, and Ollama cuts a prompt that does not fit its window. Make a model with a larger
one and tell the tool:

```
# Modelfile
FROM qwen3:4b-instruct
PARAMETER num_ctx 16384
```

```bash
ollama create qwen3-4b-instruct-16k -f Modelfile
```

and set `model = "qwen3-4b-instruct-16k"` and `context_tokens = 16384` under `[llm]`.
The tool splits conversations to fit `context_tokens`, and warns, leaving the turns
unscored, when the server's reported prompt size says the prompt was cut.

A host that is not on this machine is refused unless you also pass
`--allow-remote`; emails, phone numbers and long identifiers are then redacted
before anything is sent (a heuristic, not a guarantee). Replies are cached in
`.speakeval-cache/`, which is git-ignored and may hold fragments of your
answers. Ratings and verdicts are one small model's opinion and are not validated against
human listeners.

This is a text simulation. It does not measure real barge-in, whether people
actually interrupt at these points, or speech-recognition errors. Timing
uses the same words-per-minute estimate as `spoken_duration`.

## Log format

One JSON message per line: `conversation_id`, `role` (`user` or `assistant`),
`text`; optional `timestamp`, `language`, `elements`. See `examples/sample.jsonl`.

## Licence

Apache-2.0. Two judge prompts are vendored from ServiceNow/eva (MIT); see
`THIRD_PARTY_NOTICES`. This project is independent and not endorsed by
ServiceNow.
