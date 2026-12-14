# CLAUDE.md

## Purpose and positioning
chatbot-to-voice-eval is an offline CLI that scores saved chatbot or text-agent answers for
speakability before the agent becomes a voice agent: log in; scores, report and a suggested
voice-prompt addendum out. Offline means no network by default: only `run --judge` talks to a
model, a local one unless `--allow-remote` is given. It complements live voice-agent benchmarks such as EVA-Bench, and no
endorsement by or affiliation with any benchmark or its authors is implied.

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
- No audio and no live agent. Do not install or run code from the upstream eva repo.
- Python 3.11+ (developed on 3.12). Apache-2.0 for project code.

## Commands
```bash
uv sync                                  # setup (uses .python-version)
uv run pytest                            # test
uv run ruff check .                      # lint
uv run ruff format .                     # format
uv run speakeval validate FILE.jsonl     # validate a log (built)
uv run speakeval run FILE.jsonl          # score a log with rule and simulation metrics (built)
uv run speakeval run FILE.jsonl --config run.toml --out reports/run.json
                                         # exit 0 pass, 1 below threshold, 2 bad input
uv run speakeval run FILE.jsonl --judge  # also ask a model about undetermined cuts (local
                                         # Ollama by default); --allow-remote for other hosts
uv run speakeval compare RUN_A RUN_B     # compare two runs (not built)
```

## File map
- `src/speakability_eval/schema.py`: JSONL schema, validation, line-numbered errors
- `src/speakability_eval/templates.py`: loads and renders the vendored prompts
- `src/speakability_eval/vendor/judge_prompts.yaml`: vendored upstream prompts (unchanged)
- `src/speakability_eval/metrics/base.py`: Metric, Turn, Context, MetricResult, Span
- `src/speakability_eval/metrics/registry.py`: registry, directory and entry-point loading
- `src/speakability_eval/metrics/builtin/`: built-in rule metrics (`markup`, `urls_and_codes`,
  `structure`, `visual_references`, `rich_elements`, `numbers_dates_units`, `spoken_duration`)
  and the simulation metric `interruption_robustness`; `_common.py` holds the shared finding
  collector and `RuleMetric` base; `_key_facts.py` holds the key-fact extractor interface and
  its rule implementation; `_wrong_takeaway.py` holds the wrong-takeaway judge (prompt, verdict
  parsing, per-prefix memo, run counts)
- `src/speakability_eval/llm.py`: the one client for OpenAI-compatible chat endpoints (config,
  local/remote check, redaction, retries, call cap, disk cache, tolerant JSON parsing)
- `src/speakability_eval/scoring.py`: every scoring constant and run default, in one place
- `src/speakability_eval/turns.py`: merges assistant messages into turns, attaches user context
- `src/speakability_eval/config.py`: optional TOML config for `run`
- `src/speakability_eval/aggregate.py`: median, lower percentiles, share flagged, seconds distribution
- `src/speakability_eval/runner.py`: scores turns, builds the report and console summary
- `src/speakability_eval/cli.py`: `speakeval` entry point
- `tests/`: schema, registry, template, turn, metric, paired-example, config and run tests
  (each rule metric has its own file, with false-positive traps and evidence-offset checks);
  the dummy metric lives only here. `test_llm.py` drives the real client with a scripted
  transport, `test_judge.py` the judge with `fakes.FakeClient`; `conftest.py` blocks sockets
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
- conciseness_judge: not built
- speakability_judge: not built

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
  list, table, code fence or date). This is the headline. The turn score (weighted mean of
  metric scores, default weight 1) is secondary detail only and never flags or passes a turn.
- Pass or fail depends only on the flagged share: the run passes when it is at most
  `max_share_flagged` (0.25). There is no median condition and no turn-level threshold.
- Report: flagged turns and share, per-metric flagged count and share (plus median, p25, p10),
  the turn-score distribution, the spoken-seconds distribution (median, p75, p90, max, total),
  the worst turns and the de-duplicated voice-prompt lines (`suggested_fix`, most frequent
  first). Worst turns are flagged turns ranked by lowest metric score, then by number of
  metrics flagged, then by turn score.
- Config (TOML, all optional): `[run]` `max_share_flagged`, `worst_turns`; `[metrics]`
  `enabled`; `[weights]` and `[thresholds]` keyed by metric id; `[spoken_duration]`
  `words_per_minute` (150), `max_turn_seconds` (20, free allowance), `max_sentence_words`
  (30). Unknown keys and ids are errors, so the old `turn_threshold` and `max_share_below`
  keys are rejected. `[interruption_robustness]` `cut_points`, `seconds`, `word_boundaries`,
  `stop_lag_seconds`. `[llm]` (used only by `--judge`): `base_url` (default
  `http://localhost:11434/v1`), `model` (`qwen3:4b`), `api_key_env` (the NAME of an environment
  variable; a value that is not a valid variable name is rejected; default none), `reasoning_effort` (`none`; also
  minimal, low, medium, high, or `""` to omit), `timeout_seconds` (120), `retries` (2),
  `max_calls` (200), `cache_dir` (`.speakeval-cache`, `""` turns it off). Rule and simulation
  metrics run by default; judge metric ids are refused.
- Exit codes for `run`: 0 pass, 1 below threshold, 2 bad input (log, config, unreadable file,
  no assistant turns). `validate` still exits 1 on an invalid log.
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
  The run summary reports the share of each.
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
- Score: each distinct risk charged once at its worst severity (0.3, 0.15, 0.05), plus a
  late-answer charge when the direct answer starts after 3 seconds (leading conditions in the
  same sentence do not count). Details: facts, every cut (coverage, delivered, lost, status),
  coverage at each configured second, seconds to the answer, risky cuts by severity, three
  worst cuts with the heard prefix. The run summary gives distributions and shares
  (`summary.interruption`).

## LLM client and wrong-takeaway judge (`run --judge`)
- Off by default: without `--judge` no client is built and nothing leaves the machine.
  `--judge` needs `interruption_robustness` enabled (exit 2 otherwise).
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
- Replies may carry thinking blocks (`<think>`, also a lone closing tag), code fences or
  chatter; the last JSON object in the reply is used. Only replies that parse and validate
  are cached. The cache is one file per request hash (model, endpoint, effort, redacted
  messages); it holds replies, which can quote the answers, so keep it private.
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
- One client for any OpenAI-compatible endpoint, local Ollama by default: no vendor SDK, no new
  dependency (stdlib `urllib`), and nothing leaves the machine unless the user opts in twice
  (`--judge`, then `--allow-remote`).
- The wrong-takeaway judge is an optional layer of the simulation metric, not a `judge`-kind
  metric: it only refines cuts the rules could not decide.
- Never safe by default: a heard yes/no with an unheard condition, negation or reversal later in
  the turn stays undetermined rather than safe, so the rules do not claim what they cannot know.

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
- The judge metrics (`conciseness_judge`, `speakability_judge`) are not built; `run` uses
  rules and the interruption simulation, plus the optional wrong-takeaway judge.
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

## Open questions
- Which model should run the judge metrics? (`qwen3:4b` on a local Ollama is the default for
  the wrong-takeaway judge, chosen for size, not compared with other models.) Calls are cached
  on disk by request hash.
- How should `elements` map to rule metrics (tables, links, images)?
- How should per-turn scores aggregate to per-conversation scores? (per-run is the flagged share;
  there is no per-conversation score yet)
- Is a human listening study feasible to calibrate the scores?
- What stop lag and which cut points match real voice stacks and listeners?
