# CLAUDE.md

## Purpose and positioning
chatbot-to-voice-eval is an offline CLI that scores saved chatbot or text-agent answers for
speakability before the agent becomes a voice agent: log in; scores, report and a suggested
voice-prompt addendum out. It complements live voice-agent benchmarks such as EVA-Bench, and no
endorsement by or affiliation with any benchmark or its authors is implied.

## Rules
- Never read or print `.env`. No real keys anywhere. No sudo.
- Never commit. The repository is initialised but has no commits; leave staging to the user.
- Logs, recordings and run outputs stay out of git (`.env`, `logs/`, `runs/`, `reports/`,
  `data/private/` are ignored).
- No personal paths, step labels or plan references in any file.
- No audio and no live agent. Do not install or run code from the upstream eva repo.
- Python 3.11+ (developed on 3.12). Apache-2.0 for project code.

## Commands
```bash
uv sync                                  # setup (uses .python-version)
uv run pytest                            # test
uv run ruff check .                      # lint
uv run speakeval validate FILE.jsonl     # validate a log (built)
uv run speakeval run FILE.jsonl          # score a log with the rule metrics (built)
uv run speakeval run FILE.jsonl --config run.toml --out reports/run.json
                                         # exit 0 pass, 1 below threshold, 2 bad input
uv run speakeval compare RUN_A RUN_B     # compare two runs (not built)
```

## File map
- `src/speakability_eval/schema.py`: JSONL schema, validation, line-numbered errors
- `src/speakability_eval/templates.py`: loads and renders the vendored prompts
- `src/speakability_eval/vendor/judge_prompts.yaml`: vendored upstream prompts (unchanged)
- `src/speakability_eval/metrics/base.py`: Metric, Turn, Context, MetricResult, Span
- `src/speakability_eval/metrics/registry.py`: registry, directory and entry-point loading
- `src/speakability_eval/metrics/builtin/`: built-in rule metrics (`markup`, `urls_and_codes`,
  `structure`, `visual_references`, `rich_elements`); `_common.py` holds the shared
  finding collector and `RuleMetric` base
- `src/speakability_eval/scoring.py`: every scoring constant and run default, in one place
- `src/speakability_eval/turns.py`: merges assistant messages into turns, attaches user context
- `src/speakability_eval/config.py`: optional TOML config for `run`
- `src/speakability_eval/aggregate.py`: median, lower percentiles, share below threshold
- `src/speakability_eval/runner.py`: scores turns, builds the report and console summary
- `src/speakability_eval/cli.py`: `speakeval` entry point
- `tests/`: schema, registry, template, turn, metric, paired-example, config and run tests;
  the dummy metric lives only here
- `examples/sample.jsonl`: synthetic log
- `docs/prompt-notes.md`: template inputs, output shapes, audio assumptions
- `THIRD_PARTY_NOTICES`, `LICENSE`

## JSONL schema
One JSON object per line; blank lines are skipped. Unknown fields are rejected.
- required: `conversation_id` (non-empty string), `role` (`user` or `assistant`), `text` (string)
- optional: `timestamp` (string), `language` (string), `elements` (list of objects, each with
  a string `type`, e.g. list, table, image, link)
- Messages are grouped by `conversation_id` in file order. A new turn starts at a user
  message that follows an assistant message.
- Errors read `line N: message`.

## Metric interface
Subclass `Metric` with class attributes `id`, `version`, `kind` (`rule`, `judge`, `simulation`)
and `description`; implement `applies_to(turn, context)` (default True) and
`score(turn, context)` returning `MetricResult(score 0-1 with 1 best, flags, evidence spans,
suggested_fix)`. `MetricRegistry` loads built-ins, a user directory of `.py` files, and entry
points in group `speakability_eval.metrics`. Duplicate ids and bad kinds raise `RegistryError`.

Built-in metrics, status:
- markup: built (rule)
- urls_and_codes: built (rule)
- structure: built (rule)
- rich_elements: built (rule)
- visual_references: built (rule)
- numbers_dates_units: not built
- spoken_duration: not built
- conciseness_judge: not built
- speakability_judge: not built
- interruption_robustness: not built

Rule metrics apply to assistant turns with text only (`rich_elements` also to element-only
turns). Evidence spans are character offsets into the merged turn text. Findings in
`elements` have no offsets, so they appear as flags such as `element[0]:card:Title`.

## Turns, scoring and `run`
- Turns: consecutive assistant messages merge into one turn, joined by a blank line, with
  per-message offsets and source line numbers kept. A turn's context is the user message(s)
  just before it (`Turn.user_text`).
- Metric score: 1 minus the summed penalties of its findings, clamped to 0..1. Only the first
  3 findings per kind are charged. All constants are in `scoring.py` and were chosen by
  inspection, not fitted to listeners.
- Codes, URLs and emails the user asked for (request wording in the preceding user text) or
  that the answer says to note down are charged at 30% and flagged `*_requested` or
  `*_note_down`.
- Turn score: weighted mean of applicable metric scores (default weight 1). A turn is
  below threshold if its score is under `turn_threshold` (0.7) or any metric is under its
  threshold (default 0.75, i.e. one URL, list, table or code fence). The second rule stops a
  single severe defect hiding in the mean.
- Aggregation: median, p25, p10, min, mean and share below threshold, overall and per metric.
  The run passes when the median is at least `turn_threshold` and the share of turns below
  threshold is at most `max_share_below` (0.25). The worst turns and the de-duplicated
  voice-prompt lines (`suggested_fix`, most frequent first) are listed.
- Config (TOML, all optional): `[run]` `turn_threshold`, `max_share_below`, `worst_turns`;
  `[metrics]` `enabled`; `[weights]` and `[thresholds]` keyed by metric id. Unknown keys and
  ids are errors. Only rule metrics run; judge ids are refused.
- Exit codes for `run`: 0 pass, 1 below threshold, 2 bad input (log, config, unreadable file,
  no assistant turns). `validate` still exits 1 on an invalid log.
- Every report (console and JSON) says: "Scores are diagnostic and not validated against
  human listeners."
- `list` and `table` entries in `elements` are not scored by `rich_elements`; `structure`
  reads the text instead.

## Vendored code and licence
- Source: https://github.com/ServiceNow/eva at commit d91b9821ef92a782673aa76c6cbe152003a20c81
  (MIT, copyright ServiceNow). Only the `conciseness` and `speakability` entries of
  `configs/prompts/judge.yaml` are vendored, text unchanged; a comment header was added.
- Mark any future edit to the prompt text as a modification in the file and in
  THIRD_PARTY_NOTICES. Do not copy upstream `vendor/` or its notices.
- Keep the MIT notice in THIRD_PARTY_NOTICES in sync with any further vendoring.

## Decisions and why
- Vendor two prompts rather than depend on eva: avoids a heavy audio-oriented dependency
  and keeps the tool offline.
- English only in v1: the vendored prompts are English-first; `language_guidance` stays empty.
- Rules before LLM: cheap, deterministic, explainable checks come first; judges refine.
- No human labels: none are collected or assumed in v1.
- Judge templates take plain text with an empty interruption reference.

## Known limits
- Scores are diagnostic and not validated against human listeners.
- Rule metrics are regex heuristics, English only. Known gaps: a bare `a[1]` reads as a
  citation marker; identifiers are guessed from letter/digit mix (`2024q3-report` is
  flagged, `1234 5678` with a space is not); an enumeration is detected only when it has six
  or more items of three words or fewer; visual wording is a fixed phrase list.
- Penalties do not scale with answer length, so one emoji costs the same in 10 words as in
  200.
- The turn mean is diluted by metrics that did not fire; the per-metric threshold rule exists
  to compensate and is itself a judgement call.
- The numbers metrics and the judge and simulation metrics are not built; `run` uses rules only.
- The vendored prompts assume voice framing, tool entries and interruption tags; see
  `docs/prompt-notes.md`.
- The turn layout fed to the templates is this project's choice, not upstream's.

## Open questions
- Which model should run the judge metrics, and how are judge calls cached offline?
- How should `elements` map to rule metrics (tables, links, images)?
- How should per-turn scores aggregate to per-conversation scores? (per-run is median, lower
  percentiles and share below threshold; there is no per-conversation score yet)
- Is a human listening study feasible to calibrate the scores?
