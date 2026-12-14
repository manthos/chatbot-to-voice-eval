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
uv run speakeval run FILE.jsonl          # score a log (not built)
uv run speakeval compare RUN_A RUN_B     # compare two runs (not built)
```

## File map
- `src/speakability_eval/schema.py`: JSONL schema, validation, line-numbered errors
- `src/speakability_eval/templates.py`: loads and renders the vendored prompts
- `src/speakability_eval/vendor/judge_prompts.yaml`: vendored upstream prompts (unchanged)
- `src/speakability_eval/metrics/base.py`: Metric, Turn, Context, MetricResult, Span
- `src/speakability_eval/metrics/registry.py`: registry, directory and entry-point loading
- `src/speakability_eval/metrics/builtin/`: built-in metrics (empty)
- `src/speakability_eval/cli.py`: `speakeval` entry point
- `tests/`: schema, registry, template tests; the dummy metric lives only here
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

Built-in metrics (all status: not built):
- markup
- urls_and_codes
- structure
- rich_elements
- visual_references
- numbers_dates_units
- spoken_duration
- conciseness_judge
- speakability_judge
- interruption_robustness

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
- The vendored prompts assume voice framing, tool entries and interruption tags; see
  `docs/prompt-notes.md`.
- The turn layout fed to the templates is this project's choice, not upstream's.

## Open questions
- Which model should run the judge metrics, and how are judge calls cached offline?
- How should `elements` map to rule metrics (tables, links, images)?
- How should per-turn scores aggregate to per-conversation and per-run scores?
- Is a human listening study feasible to calibrate the scores?
