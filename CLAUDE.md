# CLAUDE.md

## Purpose and positioning
chatbot-to-voice-eval is an offline CLI that scores saved chatbot or text-agent answers for
speakability before the agent becomes a voice agent: log in; scores, report and a suggested
voice-prompt addendum out. It also compares a log before and after a change to the agent, with a
check that the facts survived. `import` converts logs from other formats first. Offline means no network by default: only `run --judge`, `compare --judge`, `replay` and
`guard-check` (unless `--rules-only`) talk to a model, a local one unless `--allow-remote` is given. It complements
live voice-agent benchmarks such as EVA-Bench, and no endorsement by or affiliation with any
benchmark or its authors is implied.

## Rules
- Never read or print `.env`. No real keys anywhere. No sudo.
- Never commit. The repository already has commits (see `git log`); leave staging and
  committing to the user.
- Logs, recordings, run outputs and the LLM cache stay out of git (`.env`, `logs/`, `runs/`,
  `reports/`, `data/private/`, `.speakeval-cache/` are ignored).
- Tests use a fake LLM client only and never touch the network (`tests/conftest.py` makes any
  socket use fail). Keys are read from a named environment variable, never from `.env`, and
  are never logged, cached or put in a report.
- No personal paths, step labels or plan references in any file.
- No audio and no live agent: `replay` asks a plain model with a system prompt, never the user's own
  agent. Do not install or run code from the upstream eva repo.
- Python 3.11+ (developed on 3.12). Apache-2.0 for project code.

## Commands
```bash
uv sync                                  # setup (uses .python-version)
uv run pytest                            # test
uv run ruff check .                      # lint
uv run ruff format .                     # format
uv run speakeval import INPUT --out FILE.jsonl
                                         # convert an OpenAI-style export, a User:/Assistant:
                                         # transcript or a CSV to the canonical JSONL (offline);
                                         # --format auto|openai|transcript|csv|jsonl, --col-* (csv),
                                         # --redact, --sample N --seed S
uv run speakeval validate FILE.jsonl     # validate a log (built)
uv run speakeval run FILE.jsonl          # score a log with rule and simulation metrics (built)
uv run speakeval run FILE.jsonl --config run.toml --out reports/run.json
                                         # exit 0 pass, 1 more than max_share_flagged flagged, 2 bad input
uv run speakeval run FILE.jsonl --judge  # also use a model: conciseness_judge, speakability_judge
                                         # and undetermined cuts (local Ollama by default);
                                         # --allow-remote for other hosts
uv run speakeval run FILE.jsonl --addendum addendum.txt
                                         # also write the suggested voice-prompt lines
uv run speakeval compare before.jsonl after.jsonl
                                         # score both with one config, pair turns, report the change
uv run speakeval compare before.jsonl after.jsonl --out reports/cmp.json --addendum addendum.txt
uv run speakeval compare before.jsonl after.jsonl --judge
                                         # judges for both logs and a model fact check per pair
uv run speakeval export-replay before.jsonl --out questions.jsonl
                                         # the user messages, ready for your own replay script
uv run speakeval guard-check --config run.toml
                                         # the guard on synthetic pairs with a known answer, rules
                                         # and the model of [llm]: false alarms, misses, failures
uv run speakeval guard-check --rules-only
                                         # the same with the rules only (no model, offline)
uv run speakeval replay examples/support/dev.jsonl --system examples/support/system.txt \
  --knowledge examples/support/knowledge.txt --config answer.toml --out runs/dev-before.jsonl
                                         # answer the questions with a model: a log of real answers
                                         # (--addendum FILE adds lines to the system message;
                                         # run the same command again to resume)
uv sync --extra chart                    # matplotlib, needed only by `chart`
uv run speakeval chart runs/compare.json --out runs/chart.png [--title TEXT] [--note TEXT]
                                         # flagged share before and after, from a compare report
```
The whole before and after experiment on real answers is in `docs/before-after-demo.md`.

## File map
- `src/speakability_eval/schema.py`: JSONL schema, validation, line-numbered errors
- `src/speakability_eval/templates.py`: loads and renders the vendored prompts (`text_turn`
  turns a scored turn into the prompt's layout, keeping its turn id)
- `src/speakability_eval/vendor/judge_prompts.yaml`: vendored upstream prompts (unchanged)
- `src/speakability_eval/metrics/base.py`: Metric, Turn, Context, MetricResult, Span
- `src/speakability_eval/metrics/registry.py`: registry, directory and entry-point loading
- `src/speakability_eval/metrics/builtin/`: built-in rule metrics (`markup`, `urls_and_codes`,
  `structure`, `visual_references`, `rich_elements`, `numbers_dates_units`, `spoken_duration`)
  and the simulation metric `interruption_robustness`; `_common.py` holds the shared finding
  collector and `RuleMetric` base; `_key_facts.py` holds the key-fact extractor interface and
  its rule implementation; `_wrong_takeaway.py` holds the wrong-takeaway judge (prompt, verdict
  parsing, per-prefix memo, run counts); `_conversation_judge.py` holds the base class and
  sampling for the two conversation judges, which are `conciseness_judge` and
  `speakability_judge` (kind `judge`)
- `src/speakability_eval/importer.py`: `import`: the four readers (`parse_json` for `openai` and
  `jsonl`, `parse_transcript`, `parse_csv`), `detect`, `convert` (skip, count, ids, sample,
  redact, write; returns the lines and an `ImportResult`), `import_file`, `Redactor`,
  `format_result`
- `src/speakability_eval/llm.py`: the one client for OpenAI-compatible chat endpoints (config,
  local/remote check, redaction (`redact`, and `redact_counted` with a count per kind, which
  `import --redact` reuses), retries, call cap, disk cache, tolerant JSON parsing, plain-text
  replies (`complete_text`), failure reasons, prompt-token check)
- `src/speakability_eval/scoring.py`: every scoring constant and run default, in one place
- `src/speakability_eval/turns.py`: merges assistant messages into turns, attaches user context
- `src/speakability_eval/config.py`: optional TOML config for `run`
- `src/speakability_eval/aggregate.py`: median, lower percentiles, share flagged, seconds distribution
- `src/speakability_eval/runner.py`: scores turns, builds the report and console summary
- `src/speakability_eval/addendum.py`: voice-prompt lines: counted per turn, near-duplicates
  merged, most frequent first, the `--addendum` file
- `src/speakability_eval/compare.py`: `compare`: pairing, per-metric and turn counts (the after
  result in parts), spoken seconds, newly flagged turns, the guard section, console text
- `src/speakability_eval/guard.py`: correctness guard, rules (facts that disappeared, appeared or
  changed), the link diff, and the lookups the model check uses (`quote_in_text`,
  `quotes_equivalent`); `spoken_forms.py` reads numbers, quantities, times and dates in written
  and spoken forms for it; `guard_judge.py` is the model check of a pair (`compare --judge`):
  prompt, reply parsing, the code checks on every finding, and `check_pair` (rules plus model
  for one pair, used by `compare` and `guard-check`)
- `src/speakability_eval/guard_check.py`: `guard-check`: the synthetic pairs (equivalent
  rewrites and real changes, built so the answer is known), the run and the console text
- `src/speakability_eval/replay.py`: `export-replay`
- `src/speakability_eval/answers.py`: `replay`: the questions file, the system message, the
  resumable run and the settings file next to the output
- `src/speakability_eval/chart.py`: `chart`: rows (the after result in three parts), labels and
  `footnote_lines` from a compare report (no plotting library needed), `render` (matplotlib,
  imported only there)
- `src/speakability_eval/cli.py`: `speakeval` entry point
- `src/speakability_eval/paths.py`: `ensure_parent`, which every command that writes a file calls first
  (`run --out` and `--addendum`, `compare`, `export-replay`, `import`, `replay` and its settings
  file, `guard-check`, `chart`), so missing parent folders are created; `tests/test_output_paths.py`
- `tests/test_importer.py`: `import`: each format, role variants, content parts, transcript
  separators, CSV quoting, CRLF, unicode, empty file, ids, sampling, redaction, the command, and
  every file of `examples/import/` imported, validated and run
- `tests/`: schema, registry, template, turn, metric, paired-example, config and run tests
  (each rule metric has its own file, with false-positive traps and evidence-offset checks);
  the dummy metric lives only here. `test_llm.py` drives the real client with a scripted
  transport, `test_llm_diagnostics.py` failure reasons, reasoning tags and the truncation check,
  `test_judge.py` the wrong-takeaway judge with `fakes.FakeClient`,
  `test_conversation_judges.py` the two conversation judges with `fakes.ScriptedJudgeClient`
  (and the real client over a scripted transport); `test_spoken_forms.py`, `test_guard.py`,
  `test_guard_judge.py`, `test_addendum.py`, `test_replay.py` and `test_compare.py` cover the
  compare feature (`fakes.CompareFake` serves the judges and the fact check);
  `test_answers.py` covers `replay` (with `fakes.AnswerFake`) and the demo scenario files,
  `test_chart.py` `chart` (the render tests skip without matplotlib);
  `test_guard_check.py` covers the synthetic pairs and the command, `test_failure_reporting.py`
  the failed-call lines and the timeout; `conftest.py`
  blocks sockets
- `examples/sample.jsonl`: synthetic log; `examples/before.jsonl` and `examples/after.jsonl`: the
  same conversations before and after a change (one fixed turn, one newly flagged, one planted
  fact change, one equivalent rewrite) for `compare`
- `examples/import/`: synthetic input for `import`, a clean and a messy file for each format
  (`openai-chat.json`, `openai-messy.jsonl`, `flat.jsonl`, `flat-messy.jsonl`, `transcript.txt`,
  `transcript-messy.txt`, `support.csv`, `messy.csv`); the personal data in them is invented
- `examples/support/`: the demo scenario: `system.txt` (a plain text-chat support agent),
  `knowledge.txt` (one invented knowledge base), `dev.jsonl` and `heldout.jsonl` (30 questions
  each, in the `export-replay` format)
- `README.md`: the short introduction for a first-time visitor (what it does, why check before adding voice (a table of four problems when text is spoken),
  install, a quickstart
  on `examples/` that needs no model, the metrics table, the chart, the demo finding, credits);
  `docs/details.md` is the long reference (config key table, judges, Ollama, replay,
  compare, guard). Keep every README command runnable offline on `examples/`
- `docs/images/before-after.png`: the chart of the held-out demo, a copy of `runs/chart.png`
  (`runs/` is ignored, `docs/images/` is tracked); regenerate it when `chart` changes
- `README.md` also has "Privacy and your data" (local by default, `--allow-remote` and heuristic
  redaction, reports and cache quote text, sharing a log only via `import --redact`, user
  responsibility and no warranty); keep it consistent with `import --redact` and the remote rules
  below
- `CONTRIBUTING.md`: tests, trying the tool on one's own logs, contributing a log without private
  data (contributors must have the right to share it; points to the README privacy section), adding a metric; `.github/workflows/ci.yml`: ruff and pytest with uv on push and pull
  request (Python 3.11, 3.12 and 3.13, no secrets, no model calls; also `uv build` and a listing of the wheel)
- `docs/report-format.md`: the fields of the `run` and `compare` JSON reports
- `examples/run.toml` (every config key, commented out at its default; a test loads it) and
  `examples/judge.toml` (a local judge config)
- `docs/prompt-notes.md`: template inputs, output shapes, audio assumptions
- `docs/before-after-demo.md`: the exact commands for the experiment on real answers
- `docs/limits.md`: "What the score does not capture": correctness against a source, dropped or
  invented information, the guard's false alarms and misses, restated and compound questions, no
  human validation, text simulation only, English only; says the guard was adjusted after the
  held-out results were seen
- `THIRD_PARTY_NOTICES`, `LICENSE`

## `import`
- `speakeval import INPUT --out FILE [--format auto|openai|transcript|csv|jsonl] [--col-conversation
  NAME] [--col-role NAME] [--col-text NAME] [--col-timestamp NAME] [--redact] [--sample N [--seed
  S]]`. Offline: no client is built and nothing is sent. Exit 0 on success, 2 on bad input (an
  `ImportFormatError`: file, then `line N`, `row N` or `item N, message M`, then what was expected;
  an unreadable or non-UTF-8 file; an empty file; nothing left to import; `--out` the same file as
  the input; `--seed` without `--sample`; `--col-*` with a format other than csv). The output
  passes `validate`: `convert` checks its own lines with `schema.iter_messages` before returning.
- Formats. `openai` (`parse_json`): a JSON value or JSONL; items are messages (an object with a
  role key: `role`, `from`, `speaker`, `author`, `sender`), conversations (an object with
  `messages`, or `conversations` holding messages (ShareGPT) or conversations, or a list of
  messages). Flat messages group by `conversation_id`/`conversation`/`session_id`/`chat_id`/
  `thread_id`, and without one form a single conversation. Text is `content`, `text`, `value`,
  `message` or `body`; a content list keeps text parts (`text`, `input_text`, `output_text`, bare
  strings, `{"value": ...}`, nested lists), joined by a newline, and counts the others
  (`non_text_parts`). `jsonl` (flat reader): one message object per line, also keeps `timestamp`,
  `language` and valid `elements`; a conversation or a JSON document is an error pointing to
  `openai`. `transcript` and `csv` as below. Auto-detection (`detect`): JSON first (flat lines with
  `text` or `conversation_id` are `jsonl`, anything else JSON is `openai`), then a CSV header with a
  role and a text column, then label lines; a failure names the first thing that was tried (a JSON
  error when the input looks like JSON). With `--col-*` and no `--format` the format is csv. The
  result says whether the format was detected or chosen.
- Roles (`map_role`): user (human, customer, client, caller, visitor, end user), assistant (ai, bot,
  agent, model, chatbot, gpt, claude, ...), and the skipped system, developer, tool (also function).
  Unknown role: error, never a guess. Skipped messages are counted by role (`skipped`) and messages
  with empty or blank text by role (`empty`), for the whole input, whatever `--sample` keeps. A
  conversation with nothing left is dropped and counted. Text is otherwise kept as it is: markup
  stays; only CRLF and CR become LF and a lone surrogate becomes U+FFFD.
- Transcripts (`parse_transcript`): a message starts at a line with a known label (`_LABEL_BY_WORD`:
  fewer words than the role words, because "Model:" or "Support:" often open a line inside an
  answer; adds Q and A), optionally bold and after a `[time]` kept as `timestamp`; the closing bold
  marker is eaten after the colon only when the label opened with one, so "Bot: **bold**" keeps its
  bold. A conversation boundary is only taken where the next line is a label and everything
  between is blank lines and rules: a `---`/`===`/`***`/`___` line, two or more blank lines, or
  one blank line when the file has no rule and some paragraph holds two labels (a conversation per
  paragraph). Rules and blank lines in a code fence do not count; a label line ends a fence
  assumption (an unbalanced fence cannot swallow the file), so a label-like line inside a fence is
  still a label. Text before the first label is ignored and counted. The detail line says which
  separator was used. It is a guess from layout; a multi-paragraph answer in a file written one
  conversation per paragraph is split.
- CSV (`parse_csv`): `csv` module over the text with `newline=""` (quoted newlines, quotes, CRLF);
  delimiter from the header line (`,` `;` tab `|`, the one giving the most columns). Column names
  in `_CSV_NAMES` (a bare `id` is not a conversation column: it may identify the message), or
  `--col-*` by exact header, by name ignoring case, spaces and hyphens, or by 1-based number. No
  conversation column: one conversation and a warning. An empty conversation cell, an unknown role
  and a row too short for the columns are errors that name `row N` (spreadsheet numbering, header
  is row 1, `(line L)` added when a quoted newline makes them differ). Blank rows are skipped.
- Ids: kept when the input has one (numbers become strings; a blank one counts as missing); a repeat
  gets `-2`, `-3` and a warning; missing ones are `conv-NNNN` (`scoring.IMPORT_ID_PREFIX`, at least
  4 digits) numbered by the conversation's position in the input, counting dropped ones, so they
  are stable across runs and across `--sample`. A generated id never equals an explicit one.
- `--sample N`: conversations kept after dropping the empty ones, ranked by SHA-256 of seed, `\0`
  and the final conversation id (seed default `scoring.IMPORT_DEFAULT_SEED`, 0), the first N kept,
  written in input order: independent of Python version and of input order.
- `--redact` (`Redactor`): card-like numbers first (13 to 19 digits in one run, or 4-4-4-4(-n) or
  4-6-5 groups split by one space or hyphen; no checksum, so a long number that is not a card can
  go; groups of four keep ISO dates and number lists safe), then `llm.redact_counted` (emails,
  phone numbers, identifiers), the same code `--allow-remote` uses, so the placeholders are
  `[email]`, `[phone]`, `[id]` and `[card]`. Applied to the text and to every string in `elements`,
  after sampling, before writing. A conversation id that redaction would change is replaced by a
  generated one (`ids_replaced`). Counts per kind are printed. `llm.redact`'s output is unchanged
  by this (a test compares it with `redact_counted`). The console and the docs say it is heuristic
  and not a privacy guarantee (`importer.REDACT_NOTICE`).
- Warnings (never errors): assistant-only export (no user message anywhere: `interruption_robustness`
  and `compare` need the user text), conversations without a user message, no assistant message,
  non-text parts dropped, transcript lines outside any message, repeated ids, a CSV without a
  conversation column.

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
suggested_fix, details)`; `details` is an optional JSON-serialisable dict that goes into the
report (`spoken_duration` puts words and seconds there). `Context.config` carries the run's
metric settings (`words_per_minute`, `max_turn_seconds`, `max_sentence_words`, and an
`interruption_robustness` dict). `MetricRegistry` loads built-ins, a user directory of `.py`
files, and entry points in group `speakability_eval.metrics`. Duplicate ids and bad kinds raise
`RegistryError`.

Built-in metrics, status:
- markup: built (rule)
- urls_and_codes: built (rule)
- structure: built (rule)
- rich_elements: built (rule)
- visual_references: built (rule)
- numbers_dates_units: built (rule)
- spoken_duration: built (rule)
- interruption_robustness: built (simulation; rules only unless `run --judge`, see below)
- conciseness_judge: built (judge; only with `run --judge`, see "Conversation judges")
- speakability_judge: built (judge; only with `run --judge`)

Rule metrics and `interruption_robustness` apply to assistant turns with text only
(`rich_elements` also to element-only turns). Evidence spans are character offsets into the merged turn text. Findings in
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
- Flagged turn: any applicable metric scores under its threshold (default 0.75, i.e. one URL,
  list, table, code fence or date; `conciseness_judge` 0.5, so only its rating 1 flags). This
  is the headline. The turn score (weighted mean of metric scores as returned in this run,
  default weight 1) is secondary detail only and never flags or passes a turn.
- Two flagged shares. Without judges (`summary.flagged_turns`, `flagged_share`; per turn
  `flagged`, `flagged_metrics`, `flag_reasons`): only rule and simulation metrics, with
  `interruption_robustness` read at its rules-only score (`details.score_without_judge`), so
  the share is deterministic and comparable across runs. With judges (`summary.with_judges`,
  null without `--judge`; per turn `flagged_with_judges`, `judge_flagged_metrics`,
  `judge_flag_reasons`): the judge metrics and the wrong-takeaway verdicts added on top. A judge
  can only add flags, so this share is never lower. A turn a judge did not score cannot be
  flagged by it; `judge_unscored` says why.
- Pass or fail depends only on one flagged share: the run passes when it is at most
  `max_share_flagged` (0.25). The share without judges decides, unless the config sets
  `run.judges_decide_exit = true` (then the share with judges; `summary.decided_by` says which).
  There is no median condition and no turn-level threshold.
- Report: flagged turns and share (both), per-metric flagged count and share (plus median, p25,
  p10; judge metrics also `unscored`),
  the turn-score distribution, the spoken-seconds distribution (median, p75, p90, max, total),
  the worst turns and the de-duplicated voice-prompt lines (`suggested_fix`, most frequent
  first; see "Voice-prompt lines"). Worst turns are flagged turns (with judges, when they ran) ranked by lowest metric
  score, then by number of metrics flagged, then by turn score.
- Config (TOML, all optional): `[run]` `max_share_flagged`, `worst_turns`, `judges_decide_exit`
  (false); `[judge]` `max_turns` (default all), `seed` (`scoring.DEFAULT_JUDGE_SEED`); `[metrics]`
  `enabled`; `[weights]` and `[thresholds]` keyed by metric id; `[spoken_duration]`
  `words_per_minute` (150), `max_turn_seconds` (20, free allowance), `max_sentence_words`
  (30). Unknown keys and ids are errors, so the old `turn_threshold` and `max_share_below`
  keys are rejected. `[interruption_robustness]` `cut_points`, `seconds`, `word_boundaries`,
  `stop_lag_seconds`. `[llm]` (used only by `--judge`): `base_url` (default
  `http://localhost:11434/v1`), `model` (`qwen3:4b-instruct`), `api_key_env` (the NAME of an environment
  variable; a value that is not a valid variable name is rejected; default none), `reasoning_effort` (`none`; also
  minimal, low, medium, high, or `""` to omit), `timeout_seconds` (unset: 300 for a local endpoint, 120 for a remote one; `llm.effective_timeout()`),
  `retries` (2), `max_calls` (200), `cache_dir` (`.speakeval-cache`, `""` turns it off), `context_tokens`
  (4096; the server's context window, see "Ollama context size"). Rule and simulation metrics
  run by default; with `--judge` the two judge metrics do too. Judge metric ids in
  `metrics.enabled` without `--judge` are an error (exit 2).
- Exit codes for `run`: 0 pass, 1 more than `max_share_flagged` of the turns flagged, 2 bad input (log, config, unreadable file,
  no assistant turns, or with `--judge` no turn scored at all because every metric was a judge
  and all were unscored). `validate` still exits 1 on an invalid log.
- `run --addendum FILE` writes the voice-prompt lines (even when the run fails the gate); an
  unwritable path is exit 2.
- The console lists five voice-prompt lines and, when the addendum holds more, says "... and N more
  in the addendum".
- Every report (console and JSON) says: "Scores are diagnostic and not validated against
  human listeners."
- `list` and `table` entries in `elements` are not scored by `rich_elements`; `structure`
  reads the text instead.

## numbers_dates_units and spoken_duration
- `numbers_dates_units` flags ISO dates, slash and dotted dates (`05/01/2026`, `5/1/26`,
  `05.01.2026`), dash ranges (`10-15`, `14:00-15:00`), 24-hour times (hour 13+, leading zero,
  seconds, `0800 hours`), unit abbreviations (`5km`, `3 kg`, `20°C`, `5'11"`), unformatted
  numbers of six or more digits, dotted versions (`2.4.1`, `v3.2`) and currency shorthand
  (`$5k`, `$1.2M`). Not flagged: small numbers, decimals, percentages, `$12.50`, `9:30`,
  `3:1`, `24/7`, `1990s`, `Python 3.12`, local phone numbers, `5-year-old`.
- It skips anything `urls_and_codes` flags (it runs that metric and reads its spans) and
  anything in code fences or inline code (`markup`'s), so a defect is charged once.
- One time, unit, version, range, long number or currency oddity alone scores at or above the
  0.75 threshold and is tolerated; a date, or any two oddities, flag the turn.
- `spoken_duration` estimates seconds as spoken words over `words_per_minute`. Markup is
  stripped before counting; digits count as the words they would be read as (`2026` is four,
  `%` one), which is an approximation. Seconds are in the metric result's `details`.
- It charges 0.02 per second beyond `max_turn_seconds` (capped at 0.6; evidence runs from the
  sentence where the allowance runs out to the end) and 0.15 per sentence over
  `max_sentence_words` spoken words (0.3 when 20 words over).

## interruption_robustness
- A text simulation of a listener cutting the voice off. It does not measure real barge-in,
  whether people interrupt at these points, or recognition errors. Every report says so.
- Key facts come from a `FactExtractor` (`_key_facts.RuleFactExtractor`); the metric also
  takes an optional `FactConfirmer` so an LLM can confirm or correct facts later. Each fact
  has a type (`direct_answer`, `action`, `condition`, `caveat` (label `warning`), `negation`
  (label `negation` or `reversal`), `follow_up`), an importance (high, medium, low) and a span.
  A warning spans its whole statement, from its cue clause to the end of the sentence
  ("Warning: this erases your settings" is not delivered when only "Warning" was heard), and
  later warning clauses of that sentence are part of it. A reversal that is only its cue word
  ("However,") spans the rest of the sentence too.
- The direct answer is matched to the question type of the last user question: yes_no (an
  opening yes/no word, or the question mirrored: "you can", "it's"), number (with qualifier
  and unit; for how long/far/much the unit family must match), date, name (title-case
  words). Open questions give `not_expected`; no match gives `not_identified`, never a guess.
  The run summary reports the share of each. Dates named by an event count as date answers
  ("the next billing date", "the same day", "your next bill", "the start of the next billing
  cycle"), so a later date-like phrase is not taken for the answer. Several questions in one
  message (two sentences ending in "?", or a question joined to another by "and" plus a
  question word or an auxiliary and pronoun: "How much is it, and when does it open?") give
  question type `multiple` when at least one expects a yes/no, number, date or name (several
  open ones give `open`): the answer is `not_identified` and no late answer is charged.
  Courtesy questions ("Can you help me?") are not counted. A single capitalised word after a
  one-word label ("Note: There ...") is not a name.
- Cuts: `sentence`, `clause`, `list_item`, `first_number`, `conclusion`, `seconds` (2, 4, 6,
  10), optional `word_boundaries` (off). Cuts snap to token ends; timing reuses
  `spoken_duration.spoken_units` (same words-per-minute estimate). Heard text is the prefix to
  the cut plus `stop_lag_seconds` (0.8) of whole words.
- Risks, decided by rules: `yes_no_before_condition` (high for yes, medium for no),
  `number_without_qualifier` (number said before the cut, unit or qualifier not heard; medium
  for the answer, low otherwise), `action_before_warning` (high), `late_negation` (a
  clause-initial negation (high) or reversal (medium) not heard after the claim began).
  A condition or warning belongs to the answer or action when it is in the same sentence or
  opens the next one; one sentence further makes the cut `undetermined`, as does a cut inside
  a multi-word answer. Undetermined cuts are never charged or counted as safe by the rules.
- A cut where a yes/no was heard is never `safe` while any later condition, negation or
  reversal in the turn is not fully heard. It is risky when a rule above decides it
  (`yes_no_before_condition`, `late_negation`); otherwise it is undetermined
  (`yes_no_before_condition` for a condition too far away to tie to the answer,
  `yes_no_before_negation` for a negation or reversal no rule could place). A fact nested in
  one already reported is not listed again.
- A condition that restates the user's own premise is not a risk ("Is there a discount if I pay
  by autopay?" and "Yes, there is a discount if you pay by autopay"). Each condition carries
  `restates_question` (`_key_facts.restates_question`): `yes` when its cue is plain (if, as
  long as, provided, assuming), it has a content word, every content word (stemmed; pronouns
  and function words left out, numbers kept) is in the user text and neither side alone has a
  negation; `partly` when at least half are, or all are under "only if"; `no` otherwise and
  always for unless, except, within N days and the like, or a negation on one side only. `yes`
  is neither risky nor undetermined; `partly` makes the cut undetermined; `no` is charged as
  before ("Is that free?" and "Yes, ... if you do it 24 hours before" stays risky).
- After a heard "No", a later negation or restriction ("not by issues at your end") agrees with
  it: it is not a `late_negation` and does not keep the cut undetermined. A reversal word
  (but, however, unfortunately, ...) after a "No" is still checked, and after a "Yes" nothing
  changed.
- Score: each distinct risk charged once at its worst severity (0.3, 0.15, 0.05), plus a
  late-answer charge when the direct answer starts after 3 seconds (leading conditions in the
  same sentence do not count). Details: facts, every cut (coverage, delivered, lost, status),
  coverage at each configured second, seconds to the answer, risky cuts by severity, three
  worst cuts with the heard prefix. The run summary gives distributions and shares
  (`summary.interruption`).

## LLM client and wrong-takeaway judge (`run --judge`)
- Off by default: without `--judge` no client is built and nothing leaves the machine (`compare`
  without `--judge` is as offline as `run`). `--judge` needs at least one of
  `interruption_robustness`, `conciseness_judge` and `speakability_judge` enabled (exit 2
  otherwise); `compare --judge` has the same rule.
- Client (`llm.py`): POST `{base_url}/chat/completions` with temperature 0 and
  `reasoning_effort` (default `none`). A host that is not loopback (`localhost`, `127.0.0.0/8`,
  `::1`) is "remote": it needs `--allow-remote`, and every message is redacted before sending
  (emails, phone numbers, identifiers of 12+ characters with a digit or 9+ digits become
  `[email]`, `[phone]`, `[id]`; a heuristic that over-removes and can miss unusual formats).
  A key is only sent to a remote host over https. Redirects are never followed; local text
  never goes through a proxy. Error messages carry the status code only, never a response
  body.
- Retries: network errors, 408/425/429 and 5xx, `retries` extra attempts with a doubling pause
  (0.5 s first); other 4xx are not retried, bad JSON is not retried. After 3 failed calls in a
  row the endpoint counts as down for the run. `max_calls` caps requests sent, retries
  included; cache hits do not count.
- Replies may carry thinking blocks (`<think>`, also a closing tag with no opening one, which
  hides everything before it; if that leaves no JSON the text before it is searched too), code
  fences or chatter; the last JSON object (or array of objects, for the conversation judges; a
  lone object counts as an array of one) in the reply is used. Only replies that parse and
  validate are cached. The cache is one file per request hash (model, endpoint, effort,
  redacted messages); it holds replies and the server's prompt token count, and the replies can
  quote the answers, so keep it private.
- Why calls failed: `LLMStats.failure_reasons` counts each failed call once, by its final
  reason: `timeout`, `connection_error`, `http_<status>`, `parse_error` (no JSON, or not the
  expected shape), `empty_reply`, `bad_response` (not a chat-completions body),
  `prompt_truncated`, `over_cap`, `endpoint_down`. The counts add up to `failures`. They are in
  `report["judge"]["failure_reasons"]` and on the console of `run` and of `compare` (for each
  log and for the fact check), which also says how many calls timed out, after how many seconds
  (`report["judge"]["timeout_seconds"]`), and to raise `llm.timeout_seconds`.
- Prompt size: the client reads `usage.prompt_tokens`. A caller may pass `check_tokens`;
  `llm.check_prompt_tokens` raises `LLMTruncatedError` (reason `prompt_truncated`) when the count
  is at least 95% of `context_tokens` (the window is full: the server cut the prompt or left no
  room for the reply), or below 60% of the characters/4 estimate for prompts of 256+ estimated
  tokens (the server saw less than was sent). Such a reply is never cached, and a cached reply
  whose stored count fails the check is asked for again. A reply with no `usage` cannot be
  checked: it is counted (`usage_unreported`) and warned about. Heuristic: a prompt cut slightly
  under the window is not detected, so set `context_tokens` to the server's real value.
- Judge (`_wrong_takeaway.py`): only for cuts the rules left undetermined (never risky or
  safe ones). The model gets JSON with `question`, `heard` (the prefix) and `full_answer`, and
  returns `misleading` (bool), `severity` (high, medium, low) and a one-line `reason`. The
  prompt is this project's own wording, not a vendored upstream prompt.
- Applied to scoring: misleading makes the cut risky with a `wrong_takeaway` risk at the
  judged severity (charged like other risks, once per distinct set of facts, at the worst
  severity); not misleading settles the cut as safe; a failed, capped or unparsable call
  leaves it undetermined and is counted. An identical (question, heard prefix, answer) is
  sent once per run, failures included.
- Report: `report["judge"]` (null without `--judge`) records `model`, `endpoint_type`, `calls`
  (requests sent), `cache_hits`, `failures` (calls that raised, including refused ones),
  `retries`, `refused_over_cap`, `refused_endpoint_down`, and the cut counts (undetermined,
  unique requests, deduplicated, misleading, not misleading, left undetermined). Each judged
  cut has a `judge` entry in its details; each turn's details carry the per-turn counts.
  The console prints the same and says when the endpoint went down or the cap was hit.
  Failures never change the exit code. The notice says verdicts are not validated.
  `failure_reasons`, `usage_unreported`, `context_tokens`, `wrong_takeaway` (whether cuts were
  asked), `conversation_judges`, `sampling` and `warnings` are added by the conversation judges.

## Conversation judges (`conciseness_judge`, `speakability_judge`)
- Kind `judge`, built on `_conversation_judge.ConversationJudgeMetric`. They run only with
  `run --judge`, through the same client, cache and `max_calls` cap as the wrong-takeaway judge
  (the cap is shared; the conversation judges ask first). Unbound (as the registry holds them)
  they apply to nothing.
- Prompts: the vendored `conciseness` and `speakability` templates, text unchanged, filled by
  `templates.render_*` with plain text turns. Turn ids are the report's own turn ids, so a
  reply matches back by id. Conciseness shows each turn's user text and answer; speakability
  only the answer. No tool entries, interruption tags (`No interruptions in this data.`) or
  language guidance.
- Calls: one conversation per call. A conversation that does not fit is split into consecutive
  turns (ids keep their numbers). Fit is a pessimistic estimate (3.5 characters per token,
  plus reply room of 60 + 160 tokens per turn for conciseness, 100 for speakability) against
  95% of `llm.context_tokens` (4096). A single turn that cannot fit is not sent (`too_long`).
  A split conversation loses the context the prompt expects (the "final turn" wrap-up allowance
  applies to the last turn of each piece).
- Reading the reply: an array of objects (a lone object or an object wrapping the array also
  works) matched to turns by `turn_id` (int, integral float or digit string). A turn stays
  unscored, and is counted by reason, when its entry is `missing`, `invalid` (rating not in the
  allowed set, bool, text, or two entries for one id) or a `null_rating`; every turn of a failed
  call is `call_failed`, of a call whose prompt was cut `prompt_truncated`, of a turn outside
  the sample `not_sampled`. Entries for ids that were not asked are ignored and counted
  (`unexpected_entries`). Unknown failure modes are dropped.
- Scores (`scoring.py`): speakability rating 0 or 1 gives 0.0 or 1.0. Conciseness rating 1, 2, 3
  gives 0.0, 0.5, 1.0; null is unscored. Conciseness' default threshold is 0.5
  (`scoring.CONCISENESS_JUDGE_THRESHOLD`), so only rating 1 flags; speakability's is the
  default 0.75, so only 0 flags. Conciseness failure modes are the flags and each maps to a
  voice-prompt line; a speakability violation maps to one line. The explanation (600 characters
  at most) is in `details`.
- Sampling: `[judge] max_turns` limits the judged turns across the whole log (default all).
  Turns are ranked by a SHA-256 of `seed`, conversation id and turn id and the first N kept, so
  the same log, limit and seed give the same turns on any Python, and both judges see the same
  turns. A sampled conversation sends only its sampled turns. `report["judge"]["sampling"]`
  has `max_turns`, `seed`, `eligible_turns`, `judged_turns`, `sampled`; each conversation
  judge reports `eligible_turns`, `judged_turns`, `scored_turns`, `unscored_turns` by reason,
  `calls`, `failed_calls`, `failure_reasons`, `truncated_calls`, `unexpected_entries`.
- Warnings (`report["judge"]["warnings"]`, printed as `WARNING:`): calls cut by the context
  window, turns too long to send, other unscored turns, replies without a token count.
- Not validated: ratings are one small model's reading of prompts written for live voice
  agents; do not compare them across models, and compare runs only with the same model and
  `context_tokens`.

## Voice-prompt lines and `--addendum`
- Each metric result may carry `suggested_fix` (one or more lines). A line is counted once per
  turn it appears in, so `turns` is a number of distinct turns, whichever metrics suggested it.
- Near-duplicates are merged (`addendum.py`, constants `scoring.ADDENDUM_*`): lines are compared
  as sets of lower-case words, and two lines merge when their Jaccard similarity is at least 0.8,
  or when one covers at least 90% of the shorter line and they share at least 50% overall. The
  merged entry keeps the wording of its most frequent member (the longer one on a tie), counts
  the turns that had any member and lists the other wordings under `similar_lines`. Equal counts
  keep the order the lines were first met. No two built-in lines are near-duplicates (a test
  checks it), so merging matters for custom metrics and reworded lines.
- A general line is dropped when a more specific line that covers it is also there
  (`addendum.COVERED_BY`, applied after merging): the speakability judge's "Write plain spoken
  sentences only: no markdown, symbols, JSON or emoji." goes when the markup metric's markdown
  line is present, and the entry that stays lists it under `covers`. The pair is declared, not
  worked out from word overlap: overlap rules dropped parallel lines about different things
  (an email address and a link, units and amounts) when tried on all built-in lines. The
  speakability judge's other line, about a term given with its translation, is not covered by
  any rule metric and stays. A custom metric's lines are never dropped this way.
- Lines that read as opposite orders when given together are replaced, when all are present,
  by one declared line (`addendum.COMBINED`, applied before merging): `interruption_robustness`'s
  "Lead with the answer" and "State the condition before the yes or no" become
  `ANSWER_FIRST_LINE` (answer in the first sentence; a condition just before the yes or no in
  that sentence). It counts the turns that had either line and lists both under `combines`.
  Either line alone is kept as it is.
- `report["suggested_voice_prompt"]` is this list. `--addendum FILE` (on `run` and `compare`)
  writes it as text, one `- line` per line, most frequent first, and replaces the file. For
  `compare` the lines come from the after log (what is still suggested); the JSON says so in
  `suggested_voice_prompt_source`.

## `compare` (before and after a change)
- `speakeval compare before.jsonl after.jsonl [--config] [--out] [--judge] [--allow-remote]
  [--addendum]`. Exit 0 when the comparison ran, 2 on bad input (a log, the config, no turn
  could be paired, a side with nothing to score, an unwritable output, a refused endpoint). It does not
  pass or fail a run: the gate stays with `run`.
- Both logs are scored by `run_messages` with one config. With `--judge` each log gets its own
  client built from the same settings, and a third client does the fact check, so each part has
  its own `llm.max_calls` cap (a compare can send up to three times the cap) and its own
  endpoint-down state; the disk cache is shared, so a repeated compare is free.
- Pairing (`compare.pair_turns`): by conversation id and turn position (`turn_id`, the position
  among answered turns, as in `export-replay`). A pair needs equal user text (whitespace
  collapsed, case kept). A turn present on one side only, or with different user text, is
  listed (`pairing.unmatched_before`, `unmatched_after`, `mismatched_user_text`) and left out of
  every figure. No paired turn at all is an error.
- A metric counts for a pair only when both sides scored it. Rule and simulation metrics are
  read at their rules-only score (`details.score_without_judge` for `interruption_robustness`),
  judge metrics at their own score and only with `--judge`; a judge metric left unscored on one
  side leaves the pair out of its row and a warning says how many.
- Per metric (`per_metric`): paired turns, flagged before and after, shares, `delta` (after
  minus before, so negative is better), and the paired counts `fixed`, `newly_flagged`,
  `unchanged` (of which `unchanged_flagged`), plus `fixed_with_fact_change` (see "Correctness
  guard" for which findings count in which figure). `delta` stays in the JSON; the console and
  the chart do not show it, because it counts a fix with a suspected fact change as an
  improvement. Overall
  (`flagged_turns`): the same over pairs with at least one metric scored on both sides, a turn
  being flagged when any such metric is under its threshold; `not_comparable` pairs (an empty
  answer, say) are counted apart. With `--judge`, `flagged_turns_with_judges` adds the judge
  metrics and the judged `interruption_robustness` score, as the run's "with judges" share does.
- `spoken_seconds`: distributions (mean, median, p75, p90, max, total) before and after over
  the pairs scored on both sides, their differences, and how many turns got shorter or longer.
  `runs.before` and `runs.after` keep each log's own summary (all its turns, paired or not).
- `fixed_turns`, `fixed_with_fact_change_turns` and the with-judges list hold every paired turn
  where some metric became clean, so a turn can be listed while another metric still flags it;
  each entry has `still_flagged` (flagged overall after, in that list's view). No count uses it.
- `newly_flagged_turns`: turns flagged after and not before, with the metrics that changed and
  their scores, the before and after text excerpts and the guard status; a turn newly flagged
  only by a judge is marked `only_with_judges`. `fixed_turns` and
  `fixed_with_fact_change_turns` list the others (the view without judges, guard rules only);
  with `--judge`, `fixed_with_fact_change_turns_with_judges` lists the turns fixed in the view
  with judges that a rule or the model suspects (null without `--judge`).
- Every report says: "Scores are diagnostic and not validated against human listeners." and the
  compare notice: one run on each side shows no causal effect, and replaying the same user
  messages against a changed agent only approximates multi-turn behaviour. A warning says when
  few turns were paired (a share then moves in big steps).
- The console shows the after result in three parts, overall (without and with judges) and for
  each metric: still flagged (`flagged_after`, newly flagged turns included), no longer flagged
  with a suspected fact change (`fixed_with_fact_change`) and no longer flagged with none
  suspected (`fixed`). The three parts, less the newly flagged, add up to the turns flagged
  before (`fixed + fixed_with_fact_change + unchanged_flagged = flagged_before`). A suspected
  change is never presented as a clean improvement; the per-metric table prints counts and a
  legend line, with no signed difference.

## Correctness guard (`compare`)
- Reported in `correctness_guard`, next to the voice result and never mixed into it: it changes
  no score, no flagged share and no delta. Its single effect is that a paired turn it marks
  `suspected` is not counted as fixed: it goes to `fixed_with_fact_change` (overall and per
  metric) instead of `fixed`. `undetermined` never blocks a fix.
- Which findings count where: the figures without judges (`flagged_turns`, the per-metric rows
  of rule and simulation metrics, `fixed_turns`, `fixed_with_fact_change_turns`) read the rules
  of the guard only, so they are deterministic and the same with or without `--judge`. The
  model's findings count only in `flagged_turns_with_judges`, in the rows of judge metrics and
  in `fixed_with_fact_change_turns_with_judges`. Each pair has `rules_status` (rules alone) and
  `status` (rules or model suspected); the report has `rules_only_pairs` next to the combined
  counts, and the console says the figures without judges use the rules only.
- Rules (`guard.py`, always on): numbers and quantities, clock times, dates, codes (long digit
  groups such as phone numbers), negations and conditions that disappeared, appeared or changed
  between the two texts. Written and spoken forms agree (`spoken_forms.py`): `14:30`, `2:30 pm`
  and `two thirty p.m.`; `05/01/2026` (both readings are tried) and `January fifth, twenty
  twenty-six`; `5 km` and `five kilometers`; `30 minutes` and `half an hour`; `$12.50` and
  `twelve dollars fifty`; `1-800-555-0199` and the digits spoken one by one. Units convert
  within one system (minutes and hours, metres and kilometres). A time with no am/pm matches
  either half of the day; a date with no year matches any year. Markup, URLs, emails,
  citation markers and list numbers are not facts. A bare `1`/`one`, ordinals, `24/7`, hedges
  such as "about" and "at least" are not compared.
- Values are compared by presence, not by count (`guard._only_here`, for numbers, quantities and
  codes): a value the other text still has, in any written or spoken form, is neither missing
  nor new even when it is said fewer or more times ("3 minutes" said three times, then "three
  minutes" once), and a value left over is reported once however often it is said. A $40 fee
  that becomes $10 is still caught: as a change from $40 to $10, or, when $10 is also in the
  first answer (a monthly rate), as "$40 is missing". The cost: one of two mentions of a value
  can be dropped without a finding.
- A closing offer or pleasantry is not a condition (`guard._closing_offer`; "if you have any
  other questions or need further assistance, feel free to ask", "let me know if you'd like
  help with that"). An `if` clause is one only when every content word of it is offer
  vocabulary (question, help, assistance, more, further, anything else, like, want, need ...) and
  every content word of the rest of its sentence is pleasantry vocabulary (feel, free, ask, let,
  know, happy, contact ...); it then makes no cue, on either side and in the quote checks.
  "If you'd like to cancel", "if the issue persists", "if you need help resetting the Hub, hold
  the button" and "if you'd like to proceed, you can cancel in the app" stay conditions. The
  lists are in `guard.py` (`_OFFER_WORDS`, `_PLEASANT_WORDS`), chosen from what the held-out
  answers showed.
- Each finding has a kind (`number`, `time`, `date`, `code`, `negation`, `condition`), a change
  (`disappeared`, `appeared`, `changed`) and a status. `suspected`: the rules are fairly sure.
  `undetermined`: they cannot tell; reported, never counted as a change or as safe: a unit
  dropped on one side (`5 km` and `five`), the same amount in another system within 10%
  (`5 km` and `3 miles`), a condition whose words remain but not as a condition ("if you are a
  member" and "members get it free"), a negation that may be said otherwise (`avoid`, `keep`,
  `only`, unless that very word was the one negated: "do not remove" and "remove" is suspected).
  A negation or condition is matched to one in the other text by the content words after it
  (stems, one shared word and a third of the shorter side); a bare "No," matches any negation in
  the other answer's first two sentences.
- Pair status: `suspected` if any finding is, else `undetermined` if any is, else `ok`;
  `identical` when the texts are equal up to whitespace (nothing is compared or sent to a model).
  Pairs without a common metric are still checked (an answer that vanished is the point).
- With `--judge`: `guard_judge.FactCheckJudge` asks the model, for each pair whose text
  differs, for the key facts that are missing, changed or added, through the same client,
  redaction, cache and call cap as the other judges. The prompt (this project's own wording, not
  a vendored one) says that formatting, a list turned into a sentence, reordered or reworded
  sentences, rounding words, left-out or added links and email addresses, and equivalent
  written or spoken forms of numbers, dates and times (`14:30` and `two thirty p.m.`) are not
  changes, and asks for each finding as `{"change": missing|changed|added, "fact",
  "before_quote", "after_quote"}` with quotes copied exactly from the answers ("missing" quotes
  before, "added" quotes after, "changed" both), reply `{"facts_preserved", "findings",
  "reason"}`. A single unusable entry is dropped and counted (`malformed`); an older reply
  shape (lists of strings) has no quotes, so none of it stands.
- The code then checks every finding (`guard_judge.judge_finding`) and discards, with a reason
  counted in `judge.correctness_guard.findings_discarded`: `no_quote` (a required quote is
  empty), `link` (a quote holds a URL or email address, or the fact names a link; links are
  not facts), `quote_not_found` (a quote is not in the answer it is about: compared word by
  word, ignoring case, markup and punctuation, with `...` joining parts), `equivalent_form`
  (the number, quantity, time, date or code of the quote is in the other answer in another
  written or spoken form, and so are the words around it, or the two quotes of a "changed"
  finding hold the same values and the same words around them) and `reworded` (no value, and
  every content word of the quote is in the other answer). A quote with a negation or condition
  is never discarded as equivalent or reworded, and neither is one whose other words differ
  ("Dr. Patel ... room 4" and "Dr. Nguyen ... room four": the number agrees, the name does not).
- A pair is suspected by the model only when a finding is left; "not preserved" with no finding
  left does not count (`unsupported_claim_pairs`). A failed or unparsable call leaves it
  unchecked (`model_unchecked`, counted by reason in `judge.correctness_guard.failure_reasons`).
  The model only adds suspicion: it never clears a finding of the rules. An identical
  (question, before, after) is sent once. The model notice says the checks are not validated.
  `judge.correctness_guard` also has `findings_kept` and `unsupported_claim_pairs`.
- Links: removed and added links and email addresses (lower case, without scheme or `www.`)
  are reported per pair (`links`) and in `correctness_guard.link_changes`, and the console says
  how many pairs lost or gained one. They change no status and block no fix.
- Report: `pairs` and counts by status, `suspected_by` (rules, model, both), `findings_by_kind`,
  and `turns` (every suspected or undetermined pair, suspected first, with its findings, the
  model's findings with their quotes, and both excerpts). The console prints the first ten.

## `guard-check`
- `speakeval guard-check [--config FILE] [--out FILE] [--allow-remote] [--rules-only]`: runs the
  guard on the pairs of `guard_check.build_pairs()` and prints false alarms, misses and failures
  for three views: the rules alone, the model alone (after the code checks) and both together
  (what `compare --judge` does). The model is the one in `[llm]` of the config, local unless
  `--allow-remote`; calls are cached and capped like any other. `--rules-only` builds no client.
- The pairs are made, not labelled: each frame is one sentence with one fact. An `equivalent`
  pair writes the same fact two ways (14 values: time, distance, duration, money, dates, phone
  number, percent, weight, period, temperature, hours, flight) or rewrites the answer for the
  ear with every fact kept (a list turned into a sentence, markdown and emoji removed, a link or
  email address left out, a table turned into a sentence, reordered sentences, contractions,
  filler). A `changed` pair has one difference from its partner: another value, a step dropped
  or added, a warning or condition dropped or added, a yes turned into a no (with and without a
  negation word), a name, place, direction or item swapped, an option dropped. At least ten of
  each; ids start `same_` or `changed_`.
- A false alarm is an equivalent pair suspected, a miss a changed pair not suspected, a failure a
  pair whose model call failed (not counted as a false alarm or a miss; in the combined view
  the rules' verdict stands). The rules alone have no false alarm on these pairs (a test checks
  it) and are expected to miss what is not a number, time, date, code, negation or condition
  (names, places, directions, items, a step dropped without a number): that is for the model.
- Output: the table, the false alarms and misses of the combined view with both texts, the
  rules' findings and the model's findings with quotes, and the model's call, cache, failure
  and discard counts (`report["judge"]`). Exit 0 when the check ran, 2 on bad input, a refused
  endpoint, an unwritable output, or when the model checked no pair at all.
- It measures the guard on these pairs with one small model, at temperature 0: not on real
  conversations, and not comparable across models.

## `export-replay`
- `speakeval export-replay LOG [--out FILE]` (standard output without `--out`): one JSON object
  per conversation, `{"conversation_id", "user_messages"}`, with one entry per answered turn, in
  order: the user message(s) just before each assistant turn, consecutive user messages joined
  by a newline. That is exactly the user text `compare` pairs on. An empty string marks a turn
  where the assistant spoke first. Trailing unanswered user messages, and conversations with no
  assistant answer, are left out. Exit 2 for a bad log, a log with nothing to replay or an
  unwritable file. `export-replay` never calls an agent; `replay` (below) can answer the questions
with a model, or replay them with your own script.

## `replay` and `chart` (the demo helpers)
- `speakeval replay QUESTIONS --system FILE --knowledge FILE [--addendum FILE] --out FILE
  [--config FILE] [--allow-remote]`. QUESTIONS is the `export-replay` format; unknown fields,
  duplicate ids, a non-list or an empty message (an assistant opener cannot be replayed) are
  errors with `line N:`. The model is the one in `[llm]` of the config (local by default); the
  client is the same as the judges' (`complete_text`: remote needs `--allow-remote`, then
  redaction, disk cache, `max_calls`, retries, prompt-token check against `context_tokens`).
- System message (`answers.compose_system`): system text, then the knowledge text under
  `Knowledge base:`, then the addendum file as it is under one heading line. Nothing else is
  added: no instruction about markdown, length or style. Knowledge before addendum so the part
  shared by the runs with and without the addendum is identical. Each question is answered at
  temperature 0 with the history of its own conversation (a multi-message conversation gets the
  model's earlier answers).
- Output: a canonical log (`validate` accepts it). A conversation is written only when every
  turn was answered, so a failed one is simply absent. Progress goes to stderr, one line each.
  `FILE.meta.json` holds the model, the endpoint type and a fingerprint (endpoint, model,
  reasoning effort, system message); an existing output is resumed only when the fingerprint
  matches, its conversations match the questions and the file parses, else exit 2 (the tool
  never overwrites or deletes an output). A cap or a dead endpoint ends the run and leaves the
  rest unattempted. Exit 0 when every question is answered, 1 when some are not (run the same
  command again), 2 on bad input, a refused endpoint, an unreadable file or a bad output.
- `speakeval chart REPORT --out IMAGE [--answering-model NAME] [--title TEXT] [--note TEXT]`:
  REPORT is a `compare --out` file. Rows: the overall flagged share (any metric), the overall
  with judges when judges ran, then each metric with paired turns and something flagged before
  or after, each with its n. Metrics with paired turns but nothing flagged on either side are
  not rows: one footnote line names them (`ChartData.quiet_metrics`). The x axis is labelled
  across the whole plotted range. `--title` replaces the neutral default
  (`chart.DEFAULT_TITLE`); `--note` adds one footnote line after the others (the guard-adjustment
  disclosure for the held-out chart goes there). The before bar is the flagged share; the
  after bar has three parts: still flagged, no longer flagged with a suspected fact change
  (hatched) and no longer flagged with none suspected, from `flagged_after`,
  `fixed_with_fact_change` and `fixed` of the report (rows of judge metrics and the overall row
  with judges also count the model's findings, and the footnote says so). A report whose parts
  do not add up to its flagged counts, or that lacks them, is refused (`ChartError`). The image
  says the number of paired turns, the answering model, the judge model or "rules only", the
  two input names, the notice that scores are diagnostic and not validated, and a footnote
  (`chart.footnote_lines`) built from the overall row's own numbers (how many of the turns
  flagged before are still flagged, no longer flagged with a suspected fact change, no longer
  flagged with none suspected, and how many are newly flagged), plus how many of all paired
  turns the guard rules suspect of a changed fact, flagged or not. The footnote and the bars
  read the same fields. The answering model is `--answering-model`, else the `model` in the
  `.meta.json` next to both input logs of the report (they must agree); with neither the chart
  is refused rather than drawn without it. matplotlib is the optional extra `chart`, imported
  only when drawing (exit 2 with the install command when it is missing). Figures are the
  report's own; nothing is recomputed.
- The protocol is in `docs/before-after-demo.md`: the addendum comes only from the dev log and
  the chart only from the held-out logs. The tool does not enforce it. The guard's rules were
  adjusted after the held-out results were seen (the two false alarms above), so the held-out
  logs are no longer an independent test of the guard; see `docs/limits.md`.
- The scenario files contain no email, phone number or long identifier (a test checks that
  redaction leaves them unchanged) and only `*.example.com` hosts.

## Ollama context size
Ollama cuts a prompt that exceeds `num_ctx` without returning an error (it only logs a warning
on the server), and the conciseness prompt alone is roughly 2,500 to 3,000 tokens before any
conversation. Raise the window with a Modelfile:
```
# Modelfile
FROM qwen3:4b-instruct
PARAMETER num_ctx 16384
```
```bash
ollama pull qwen3:4b-instruct
ollama create qwen3-4b-instruct-16k -f Modelfile
```
then in the run config set the model and tell the tool the window it must fit:
```toml
[llm]
model = "qwen3-4b-instruct-16k"
context_tokens = 16384
```
`ollama show qwen3-4b-instruct-16k` lists `num_ctx` under Parameters. Use a new model name:
the cache key holds the model name, so an overwritten name could serve replies computed under
the old window (a cached reply whose stored token count fails the check is asked for again).
A larger window costs memory (the key-value cache grows with it); 8192 to 16384 suits the
judges. Other servers have their own setting (llama.cpp `--ctx-size`, vLLM `--max-model-len`);
set `context_tokens` to match. Do not set it above the real window: the tool would then send
prompts the server cuts.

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
- `import` is a separate command and not a reader inside `run`: every other command keeps one
  validated input, and the conversion (what was skipped, which ids were made up, what was
  redacted) is reported once, where the user can read it, instead of on every run.
- `import` reuses `llm.redact` through `redact_counted` rather than a second redactor, so the
  remote path and the import path cannot drift apart; the card rule is import-only because adding
  it to the remote path would change what existing runs send and the cache keys.
- An unknown role is an error, not a skipped message: a log silently losing a speaker would be
  scored as if the conversation were whole.
- Judge templates take plain text with an empty interruption reference.
- Default model `qwen3:4b-instruct`: plain `qwen3:4b` always thinks, which costs tokens and,
  within an output limit, can leave an empty reply. Thinking output is still tolerated.
- Judges are reported apart from the rules: the share without judges decides the exit code by
  default because it is deterministic and comparable across runs; a model's ratings can move
  with the model, the window and the sample.
- The wrong-takeaway judge's effect on `interruption_robustness` is kept out of the without-judges
  share by also computing that metric's rules-only score.
- One client for any OpenAI-compatible endpoint, local Ollama by default: no vendor SDK, no new
  dependency (stdlib `urllib`; matplotlib is only the optional `chart` extra), and nothing leaves the machine unless the user opts in twice
  (`--judge`, then `--allow-remote`).
- The wrong-takeaway judge is an optional layer of the simulation metric, not a `judge`-kind
  metric: it only refines cuts the rules could not decide.
- Never safe by default: a heard yes/no with an unheard condition, negation or reversal later in
  the turn stays undetermined rather than safe, so the rules do not claim what they cannot know.

- `compare` reads logs, not saved run reports: both sides must be scored with identical config
  and judge settings, which only holds if this tool does the scoring.
- The guard is kept apart from the voice result so a rewrite that "fixes" speakability by
  dropping facts cannot look like a win; a fixed turn it suspects is counted separately instead.
- The guard says `undetermined` rather than guess: a fact a rule cannot place is neither a change
  nor safe, as with the undetermined cuts of `interruption_robustness`.
- The fact-check model can only add suspicion, never clear a rule finding, for the same reason
  the wrong-takeaway judge can only add flags: the offline result stays deterministic.
- `compare --judge` builds a client per log (and one for the fact check) instead of sharing one,
  so a call cap or an endpoint failure during the first log cannot starve the second.
- The figures without judges read only the rules of the guard, so a model that invents a change
  cannot move a deterministic figure; the model counts in the figures with judges only.
- A model finding must be quoted and the code checks the quote: a small model that says "not
  preserved" with nothing to show is not believed, and a quote cannot hide a changed name
  behind an equal number (the words around a value must agree too). Links are reported apart.
- The guard check builds its answers instead of labelling them, so it can be rerun with any model
  and no human judgement enters; the cost is that the pairs are simple and few.
- A general addendum line is dropped only when a declared more specific line is present
  (`COVERED_BY`), not by word overlap, which also removed parallel lines.
- The default timeout is longer for a local endpoint (300 s) than for a remote one (120 s): a
  local model loads on the first call and may read a long prompt slowly.
- Near-duplicate voice-prompt lines are merged by word overlap, not meaning: cheap, explainable
  and conservative; two lines that say the same thing in different words both stay.
- A restated condition is recognised by word overlap with the user text and only for plain
  cues; when the overlap is incomplete the cut is undetermined, not safe, as elsewhere in the
  simulation. With several questions the direct answer is not located at all rather than
  matched to one of them.

## Known limits
- Scores are diagnostic and not validated against human listeners.
- Rule metrics are regex heuristics, English only. Known gaps: a bare `a[1]` reads as a
  citation marker; identifiers are guessed from letter/digit mix (`2024q3-report` is
  flagged, `1234 5678` with a space is not); an enumeration is detected only when it has six
  or more items of three words or fewer; visual wording is a fixed phrase list.
- Penalties do not scale with answer length, so one emoji costs the same in 10 words as in
  200.
- The turn mean is diluted by metrics that did not fire, which is why it no longer decides
  anything; the per-metric threshold (0.75 default) is a judgement call.
- The conversation judges rate saved chat text with prompts written for live voice agents (see
  `docs/prompt-notes.md`); their ratings are one small model's, not validated, and not
  comparable across models. The truncation check is a heuristic on the server's token count.
  A split or sampled conversation shows the model fewer turns than the prompt assumes.
- The wrong-takeaway judge is one small model's opinion at temperature 0: not validated
  against human listeners or against other models, and its severity is the model's. Redaction
  is heuristic, so `--allow-remote` can still send identifying text it did not recognise.
  The cache can hold fragments of judged answers.
- `interruption_robustness` is regex heuristics, English only: imperative verbs, warning,
  condition and negation words are fixed lists; a far-away warning cannot be tied to its step
  (undetermined); only yes/no answers are checked against later conditions, negations and
  reversals, and with the rules alone many of those cuts stay undetermined; a warning or
  reversal is taken to run to the end of its sentence; the stop lag and cut points are
  assumptions, not measured listener behaviour.
- The restated-condition rule, the agreeing-negation rule after "No", the event dates, the
  several-questions rule and the label rule for names were tuned on the false alarms of one
  run over the demo's dev answers (`examples/support/dev.jsonl` replayed); the held-out
  answers were not used for them (the guard is the next entry). Tests use other wordings, but the rules may still fit that set
  better than others. Word overlap misses a premise restated with other words (`partly` or
  `no`) and irregular forms ("paid" and "pay"); "don't" makes a clause a warning, not a
  condition; several questions joined without "and" or a question mark count as one; an
  agreeing negation after "No" is assumed from its position, not its meaning.
- The two guard rules for closing offers and for repeated values were written after looking at
  the guard's findings on the held-out answers (`runs/heldout-before.jsonl` against
  `runs/heldout-after.jsonl`), not on the dev ones. No voice metric, threshold or addendum text
  was changed. The guard's figures on those 30 questions are therefore not an independent test
  of the guard, and the vocabulary of the closing-offer rule fits those answers better than
  others. Other false alarms seen there were left alone: a negation said in other words ("nothing"
  and "no cost", "without any charge") is still reported, and so is a closing offer followed by
  an instruction ("if you'd like to proceed, you can cancel in the app").
- Spoken-word counts and seconds are an estimate: no pronunciation, pauses, abbreviations
  read as words, or language other than English. Sentence splitting is a regex and knows only
  a few abbreviations.
- `numbers_dates_units` is regex heuristics: any `digits-digits` is read as a range (so a score
  such as `3-2` is flagged), `05/01/2026` is flagged however it is meant, single-letter units
  are only recognised when glued to the number (`5m`, not `5 m`), and ambiguous words such as
  `5 in` are ignored.
- The vendored prompts assume voice framing, tool entries and interruption tags; see
  `docs/prompt-notes.md`.
- The turn layout fed to the templates is this project's choice, not upstream's.

- `compare` pairs by position and user text only. If the after agent answers with a different
  number of messages per turn, or a later user message depended on an earlier answer, pairs can
  drift or be unmatched; the report lists them but cannot repair them. One run per side cannot
  tell a change of the agent from the model's own variation.
- `replay` answers each question alone (plus the history of its own conversation) at temperature
  0 with one model: the demo's answers are that model's, not a deployed agent's. The addendum is
  given to it as text; whether a voice stack follows the same lines is not tested. With 30 paired
  turns a share moves in steps of about 3 points, and one replay on each side cannot separate the
  addendum from the model's own variation (see `compare`). `--allow-remote` redacts the system
  message and the knowledge base as well, so a knowledge base with emails or phone numbers would
  reach the model as placeholders.
- The guard is regex heuristics for English. It compares only numbers, times, dates, codes,
  negations and conditions: a lost name, instruction or a flipped yes/no with no negation word
  goes unseen without `--judge`. Number words are read in plain forms ("twenty-five", "two
  thousand and six"), not "a couple" or "dozens"; `one` alone and ordinals are ignored; a
  fraction is read only as digits (`1/2`); "pounds" is a weight, not money; a slash date without
  a year is read as a fraction; a negation or condition is matched by shared words, so a flip
  that keeps one negation elsewhere in the same context can pass; a rewording can be flagged;
  counts are not compared (see "Correctness guard").
  Equivalence across systems (km and miles) is only recognised within 10%.
- The model fact check is one small model's opinion, not validated against human reviewers or
  other models, and it can invent or miss a change. The code checks catch invented quotes, links,
  and values or words that are in the other answer; they cannot catch an invented change whose
  quotes are real and whose words differ (a reworded sentence quoted whole). Redaction before `--allow-remote` is as
  heuristic here as for the other judges; the cache can hold fragments of both answers.

- `replay` goes through the judges' client rather than a second one, so remote, redaction, cache
  and cap behave the same; the answering model and the judge model are set by two config files.
- The output of `replay` is refused rather than merged when its settings changed: one log must
  not mix answers made under different prompts or models.
- The README is short on purpose and states the demo finding as one run with a 4B model, no
  causal claim; the full reference lives in `docs/details.md`.
- `chart` reads the answering model from the replay settings files instead of the compare
  report: `compare` reads logs only and cannot know it.

- `import` reads only what the three formats say: it does not know a vendor's export layout
  beyond the shapes listed (no ChatGPT `mapping` export, no wide CSV with one column per speaker),
  and a text label outside `_LABEL_BY_WORD` is not a label. Conversation boundaries in a
  transcript are a guess from layout. Redaction is heuristic and not a privacy guarantee (see
  `--redact`); it does not touch names, addresses or free-text details, and it has no card
  checksum. Content parts other than text are dropped, and a message that was only an image is
  counted as empty. Tool calls and results are skipped, so a turn that was only a tool call
  is absent. The `jsonl` reader drops fields it does not know. English role words only.

## Open questions
- Which model should run the judges? (`qwen3:4b-instruct` on a local Ollama is the default,
  chosen for size and for not thinking, not compared with other models.) Calls are cached
  on disk by request hash.
- How should `elements` map to rule metrics (tables, links, images)?
- How should per-turn scores aggregate to per-conversation scores? (per-run is the flagged share;
  there is no per-conversation score yet)
- Is a human listening study feasible to calibrate the scores?
- How should a compare over many runs per side (to see the model's own variation) be reported?
- Should the guard learn names and imperative steps, or is the model check the right place?
  (`guard-check` shows which of its pairs the rules miss; which models close the gap is open.)
- How many and which synthetic pairs make the guard check trustworthy for choosing a model?
- What stop lag and which cut points match real voice stacks and listeners?
