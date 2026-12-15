# CLAUDE.md

## Purpose
`speakeval` is an offline CLI that scores saved chatbot or text-agent answers for speakability
before the agent becomes a voice agent: log in; scores, a report and a suggested voice-prompt
addendum out. It also compares a log before and after a change, with a check that the facts
survived; it complements live voice-agent benchmarks such as EVA-Bench, with no endorsement by or
affiliation with any benchmark or its authors.

## Keeping this file
- Update this file at the end of every task, when a command, module, metric or rule changed.
- Keep it under 150 lines. Put detail in `docs/design.md` and leave a one-line pointer here.

## Rules
- Never read or print `.env`. No real keys anywhere. No sudo.
- Never commit; the user stages and commits.
- `.env`, `logs/`, `runs/`, `reports/`, `data/private/` and `.speakeval-cache/` stay out of git.
- No personal paths, step labels or plan references in any file.
- Offline by default: only `run --judge`, `compare --judge`, `replay` and `guard-check` (unless
  `--rules-only`) talk to a model, a local one unless `--allow-remote` is given.
- Tests use a fake LLM client only and never touch the network (`tests/conftest.py` fails any
  socket use). Keys are read from a named environment variable, never logged, cached or reported.
- No audio and no live agent: `replay` asks a plain model, never the user's own agent. Do not
  install or run code from the upstream eva repo.
- Python 3.11+ (developed on 3.12). Apache-2.0 for project code.

## Commands
```bash
uv sync                                  # setup (uses .python-version)
uv run pytest                            # test (no network)
uv run ruff check . && uv run ruff format .
uv run speakeval import INPUT --out FILE.jsonl      # OpenAI-style JSON(L), User:/Assistant: text or CSV
                                         # to canonical JSONL; --format, --col-*, --redact, --sample N --seed S
uv run speakeval validate FILE.jsonl     # exit 1 on an invalid log
uv run speakeval run FILE.jsonl [--config run.toml] [--out reports/run.json] [--addendum FILE] [--judge]
                                         # exit 0 pass, 1 flagged share over max_share_flagged, 2 bad input
uv run speakeval compare before.jsonl after.jsonl [--config ..] [--out ..] [--addendum ..] [--judge]
                                         # exit 0 when it ran, 2 on bad input
uv run speakeval export-replay before.jsonl --out questions.jsonl
uv run speakeval replay questions.jsonl --system system.txt --knowledge knowledge.txt \
  --config answer.toml --out runs/before.jsonl [--addendum FILE]     # resumable; exit 1 if some unanswered
uv sync --extra chart && uv run speakeval chart runs/compare.json --out runs/chart.png [--title T --note T]
uv run speakeval guard-check [--config run.toml | --rules-only]
```
The whole before and after experiment is in `docs/before-after-demo.md`.

## File map
All paths below are under `src/speakability_eval/` unless noted.
- `schema.py`: JSONL schema, validation, line-numbered errors
- `importer.py`: `import` (readers, detection, ids, sampling, redaction)
- `turns.py`: merges assistant messages into turns, attaches user context
- `scoring.py`: every scoring constant and run default
- `config.py`: optional TOML config for `run`; `aggregate.py`: median, percentiles, shares
- `runner.py`: scores turns, builds the report and console summary
- `addendum.py`: voice-prompt lines (counting, merging, the `--addendum` file)
- `metrics/base.py`, `metrics/registry.py`: Metric, Turn, Context, MetricResult, Span; registry
- `metrics/builtin/`: the rule metrics, `interruption_robustness` and the two conversation
  judges; `_common.py`, `_key_facts.py`, `_wrong_takeaway.py`, `_conversation_judge.py` are helpers
- `llm.py`: the one client for OpenAI-compatible endpoints (local check, redaction, retries, cap, cache)
- `templates.py`, `vendor/judge_prompts.yaml`: vendored upstream judge prompts and their rendering
- `compare.py`: `compare` (pairing, per-metric counts, spoken seconds, newly flagged turns)
- `guard.py`, `spoken_forms.py`, `guard_judge.py`: correctness guard rules, spoken forms, model fact check
- `guard_check.py`: `guard-check` on synthetic pairs with a known answer
- `replay.py`: `export-replay`; `answers.py`: `replay`; `chart.py`: `chart`
- `paths.py`: `ensure_parent`, called before every file write; `cli.py`: `speakeval` entry point
- `tests/` (repo root): one file per feature; `fakes.py` holds the fake clients
- `examples/`: `sample.jsonl`, `before.jsonl`/`after.jsonl`, `import/`, `support/` (demo scenario),
  `run.toml`, `judge.toml`; every README command must run offline on them
- `docs/`: see "Where the detail is"

## JSONL schema
One JSON object per line; blank lines skipped; unknown fields rejected; errors read `line N: ...`.
- required: `conversation_id` (non-empty string), `role` (`user` or `assistant`), `text` (string)
- optional: `timestamp` (string), `language` (string), `elements` (list of objects, each with a
  string `type`)
- Messages are grouped by `conversation_id` in file order. A new turn starts at a user message
  that follows an assistant message.

## Metric plugin interface
Subclass `Metric` with class attributes `id`, `version`, `kind` (`rule`, `judge`, `simulation`) and
`description`; implement `applies_to(turn, context)` (default True) and `score(turn, context)`
returning `MetricResult(score 0-1 with 1 best, flags, evidence spans, suggested_fix, details)`.
`MetricRegistry` loads built-ins, a user directory of `.py` files and entry points in group
`speakability_eval.metrics`; duplicate ids and bad kinds raise `RegistryError`. Details in
`docs/design.md`. A new metric also needs its constants in `scoring.py`, a `tests/test_<metric>.py`
and a row in the README table and below.

| id | kind | version | status |
|---|---|---|---|
| `markup` | rule | 0.1.0 | built-in |
| `urls_and_codes` | rule | 0.1.0 | built-in |
| `structure` | rule | 0.1.0 | built-in |
| `rich_elements` | rule | 0.1.0 | built-in |
| `visual_references` | rule | 0.1.0 | built-in |
| `numbers_dates_units` | rule | 0.1.0 | built-in |
| `spoken_duration` | rule | 0.1.0 | built-in |
| `interruption_robustness` | simulation | 0.2.0 | built-in; rules only unless `run --judge` |
| `conciseness_judge` | judge | 0.1.0 | built-in; only with `run --judge` |
| `speakability_judge` | judge | 0.1.0 | built-in; only with `run --judge` |

## Vendored code and licence
- Source: https://github.com/ServiceNow/eva at commit d91b9821ef92a782673aa76c6cbe152003a20c81
  (MIT, copyright ServiceNow). Only the `conciseness` and `speakability` entries of
  `configs/prompts/judge.yaml` are vendored, text unchanged, with a comment header added.
- Mark any edit to the prompt text as a modification in the file and in `THIRD_PARTY_NOTICES`.
  Do not copy upstream `vendor/` or its notices. Keep the MIT notice in sync with any vendoring.

## Where the detail is
- `docs/design.md`: the spec of every command and feature, the scoring rules, the decisions and why.
- `docs/limits.md`: what the score does not capture, known limits.
- `docs/details.md`: user reference (config keys, judges, Ollama, replay, compare, guard).
- `docs/report-format.md`: report fields. `docs/prompt-notes.md`: judge prompt inputs and outputs.
- `docs/before-after-demo.md`: the demo commands. `README.md` and `CONTRIBUTING.md`: for visitors.

## Do not claim
- That scores are validated against human listeners, or that they measure comprehension.
- That `interruption_robustness` measures real barge-in; it is a text simulation.
- That a "suspected" fact change is confirmed, or that the guard finds every change.
- A causal effect or a general result from the demo: one run on each side, one small model.
- That held-out figures independently test the guard (its rules were adjusted after them).
- That redaction is a privacy guarantee, or that anything is sent off the machine without
  `--judge` (or `replay`, `guard-check`) and `--allow-remote`.
- Endorsement by or affiliation with EVA-Bench, ServiceNow or any benchmark.
- Support for languages other than English.
