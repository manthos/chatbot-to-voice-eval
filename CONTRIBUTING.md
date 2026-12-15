# Contributing

## Run the tests

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Tests never touch the network or a model: `tests/conftest.py` makes any socket use fail, and
model calls go through a fake client. CI (`.github/workflows/ci.yml`) runs the same commands on
Python 3.11, 3.12 and 3.13 with no secrets, and builds the wheel.

## Try the tool on your own logs

Everything runs on your machine; a model is used only with `--judge` (and `replay`, `guard-check`), a local one by default, and only `--allow-remote` sends text off your machine.

```bash
uv run speakeval import my-export.json --out data/private/log.jsonl   # or .txt, .csv
uv run speakeval validate data/private/log.jsonl
uv run speakeval run data/private/log.jsonl
```

`import` reads OpenAI-style messages (JSON or JSONL), plain `User:` / `Assistant:` transcripts and
CSV, and says which format it found; see [docs/details.md](docs/details.md#importing-a-log).
Keep your logs in `data/private/`, `logs/` or `runs/`: git ignores them.

## Contribute a log without sharing private data

A real log helps most when it shows a failure the rules miss. Only share one you own, or are
allowed to share. You are responsible for having the right to share what you submit; see
[Privacy and your data](README.md#privacy-and-your-data).

1. Convert it with redaction: `uv run speakeval import my-export.json --out shared.jsonl --redact`.
   Add `--sample 20` to share a few conversations rather than all.
2. **Read the whole output by hand.** Redaction is heuristic and not a privacy guarantee: it
   replaces emails, phone numbers, long identifiers and card-like numbers, and it misses names,
   addresses, order details and anything unusual.
3. Edit out what is left, then share the file.

If you cannot share text at all, run `speakeval run log.jsonl --out report.json` and send only
the metric scores (`summary` and the per-metric counts), not the `worst_turns` excerpts or
any answer text.

## Add a metric

A metric is a class with `id`, `version`, `kind` (`rule`, `judge` or `simulation`) and
`description`, and a `score(turn, context)` that returns a `MetricResult` (score from 0 to 1,
1 best; flags; evidence spans; an optional `suggested_fix`).

1. Put it in `src/speakability_eval/metrics/builtin/` (copy a small one such as
   `visual_references.py`). Built-in metrics are found automatically: drop the file there.
2. Put its penalties and thresholds in `src/speakability_eval/scoring.py`.
3. Write `tests/test_<metric>.py` with false-positive traps and evidence-offset checks, as the
   existing rule metrics do.
4. Add it to the metrics table in `README.md` and to `CLAUDE.md`, and describe it in
   [docs/design.md](docs/design.md), which holds the design notes for every metric and command.

A metric can also live outside the package: a `.py` file in a user directory, or an entry
point in the group `speakability_eval.metrics`.
