# Details

The long reference: interruption robustness, judges, replay, compare, the guard and `import`. The short introduction is in [../README.md](../README.md); the fields of the JSON reports are in [report-format.md](report-format.md).

Scores are diagnostic and not validated against human listeners. The tool reads a JSONL log of saved
answers and never calls a live agent. It makes no network call unless you ask for a model with
`--judge`, `replay` or `guard-check` (without `--rules-only`); that model is a local one unless
you also pass `--allow-remote`, and only `--allow-remote` sends text off the machine.

## Quick start

```bash
uv sync
uv run speakeval validate examples/sample.jsonl
uv run speakeval run examples/sample.jsonl
uv run speakeval run examples/sample.jsonl --config examples/run.toml --out reports/run.json
uv run speakeval run examples/sample.jsonl --addendum addendum.txt
uv run speakeval compare examples/before.jsonl examples/after.jsonl
uv run speakeval export-replay examples/before.jsonl --out questions.jsonl
uv run pytest
uv run ruff check .
```

`run` prints a summary and exits 0 when the share of flagged turns is within
the limit (default 25%), 1 when more than `max_share_flagged` of the turns are
flagged, and 2 on bad input. A turn is flagged when any metric scores below its
threshold (default 0.75). `--out` writes the full JSON report: every metric
result with evidence offsets, the distributions, the worst turns and the
suggested voice-prompt lines (fields in [report-format.md](report-format.md)).
The 25% is a judgement call: set it for your own data. `run` prints five
voice-prompt lines and says how many more the addendum holds.

### Config keys

`--config FILE` takes a TOML file; every key is optional, and unknown sections and keys are
errors. [`examples/run.toml`](../examples/run.toml) lists them all, commented out at their
defaults; [`examples/judge.toml`](../examples/judge.toml) is a small config for local judges.

| Section | Key | Default | Meaning |
| --- | --- | --- | --- |
| `[run]` | `max_share_flagged` | 0.25 | exit 1 when more than this share of turns is flagged |
| | `worst_turns` | 5 | worst turns listed in the report |
| | `judges_decide_exit` | false | the exit code uses the share with judges |
| `[spoken_duration]` | `words_per_minute` | 150 | speaking rate for the seconds estimate |
| | `max_turn_seconds` | 20 | free allowance per turn |
| | `max_sentence_words` | 30 | longer spoken sentences are flagged |
| `[interruption_robustness]` | `cut_points` | sentence, clause, list_item, first_number, conclusion, seconds | where the voice is cut |
| | `seconds` | 2, 4, 6, 10 | cuts after this much speech |
| | `word_boundaries` | false | also cut after every word |
| | `stop_lag_seconds` | 0.8 | words still spoken after the cut |
| `[metrics]` | `enabled` | all rule and simulation metrics | metric ids to run (judge ids need `--judge`) |
| `[weights]` | metric id | 1.0 | weight in the secondary turn score |
| `[thresholds]` | metric id | 0.75 (`conciseness_judge` 0.5) | a turn is flagged under it |
| `[judge]` | `max_turns` | all | judge a seeded sample of turns |
| | `seed` | 20260101 | picks the sample |
| `[llm]` | `base_url` | `http://localhost:11434/v1` | any OpenAI-compatible chat endpoint |
| | `model` | `qwen3:4b-instruct` | the model |
| | `api_key_env` | none | NAME of an environment variable holding the key |
| | `reasoning_effort` | `none` | or minimal, low, medium, high, `""` to omit |
| | `timeout_seconds` | 300 local, 120 remote | wait per reply |
| | `retries` | 2 | extra attempts |
| | `max_calls` | 200 | requests per run, retries included |
| | `cache_dir` | `.speakeval-cache` | `""` turns the cache off |
| | `context_tokens` | 4096 | the server's real context window |

`[llm]` is used by `--judge`, `replay` and `guard-check` only.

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

This is a text simulation. It does not measure real barge-in, whether people
actually interrupt at these points, or speech-recognition errors. Timing
uses the same words-per-minute estimate as `spoken_duration`.

## Judges (`--judge`, off by default)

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
were judged. Failed calls are counted by reason (timeout, HTTP status, parse error) in `run`
and in `compare`. `timeout_seconds` under `[llm]` sets how long to wait for one reply; unset, it
is 300 for a local endpoint (a local model has to load, and a CPU reads a long prompt slowly)
and 120 for a remote one.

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
ollama pull qwen3:4b-instruct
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

## Answers from a model, and a chart

For a demonstration on real answers, `examples/support/` holds an invented knowledge base, a
plain text-chat support prompt and 60 questions (30 dev, 30 held-out). `speakeval replay`
answers questions with a model (local Ollama by default; cached and resumable), and
`speakeval chart` draws the flagged share before and after from a `compare` report (needs
`uv sync --extra chart`). The commands, in the order that keeps the addendum from dev and the
chart from held-out, are in [docs/before-after-demo.md](before-after-demo.md).

## Comparing before and after

```bash
uv run speakeval export-replay before.jsonl --out questions.jsonl   # your replay script's input
# ... replay the questions against the changed agent and log the answers as after.jsonl ...
uv run speakeval compare before.jsonl after.jsonl --out reports/cmp.json --addendum addendum.txt
```

`export-replay` writes one JSON object per conversation, `{"conversation_id", "user_messages"}`,
with one entry per answered turn in order (an empty string marks a turn where the assistant
spoke first). `export-replay` never calls an agent; replay the questions with your own script,
or with `speakeval replay` (below).

`compare` scores both logs with the same config (and the same judge settings with `--judge`),
then pairs turns by conversation id and position. A pair needs the same user text; a turn
without a partner, or with different user text, is listed and left out instead of being paired.
For the paired turns it reports, per metric and overall, the flagged share before and the same
turns after, in three parts: still flagged, no longer flagged with a suspected fact change, and
no longer flagged with none suspected (the middle part is never counted as an improvement);
the spoken-seconds distributions before and after; and the newly flagged turns. A metric counts for
a pair only when both sides scored it. Exit code 0 means the comparison ran, 2 bad input.

`fixed_turns` and `fixed_with_fact_change_turns` in the JSON list every turn where some metric
became clean, so a turn can appear there while another metric still flags it; each entry has
`still_flagged` to say so. The counts only treat turns that are no longer flagged by any metric
as fixed ([report-format.md](report-format.md)).

With `--judge` each log gets its own client built from the same `[llm]` settings (so each has
its own `max_calls` cap, and a compare can send up to three times the cap) and a third client
does the fact check; replies are cached, so a repeated compare costs nothing. Without `--judge`
`compare` makes no network call.

One run on each side shows no causal effect, and replaying the same user messages against a
changed agent only approximates a multi-turn conversation, since later user messages were
written for the earlier answers. The report and console say so. `examples/before.jsonl` and
`examples/after.jsonl` are a small synthetic pair: one turn fixed, one newly flagged, one with a
planted fact change.

### Correctness guard

A rewrite can sound better by losing something. Next to the voice result, `compare` always runs
a rule check on each pair for numbers, quantities, times, dates, phone-number-like codes,
negations and conditions that disappeared, appeared or changed. Equivalent spoken forms are
accepted (`14:30` and "two thirty p.m.", `5 km` and "five kilometers", `05/01/2026` and
"January fifth, twenty twenty-six"). Each finding is `suspected` or, when the rules cannot decide
(a unit dropped, a conversion rounded, a condition reworded), `undetermined`.

With `--judge` a model also reads each pair whose text differs and lists missing, changed or
added key facts. Each finding has to quote the answers exactly, and the code throws it away when
the quote is not in the answer, when it is about a link, or when the same number, date or time
is in the other answer in another form ("14:30" and "two thirty p.m."). Removed and added links
are listed apart, not as fact changes. The model can add suspicion but never clears a rule
finding.

The guard changes no score and no flagged share. Its one effect: a turn with a suspected fact
change is not counted as fixed (it is shown as "fixed, but a fact change is suspected"). The
figures without judges use the rules of the guard only; the model's findings count only in the
figures with judges. It is a heuristic for English and does not read meaning: a lost name or
instruction goes unseen without `--judge`, and a model's check is one small model's opinion,
not validated.
What the scores and the guard do not capture is in [docs/limits.md](limits.md).

### Checking the guard

```bash
uv run speakeval guard-check --config run.toml          # rules and the model of [llm]
uv run speakeval guard-check --rules-only               # rules only, no model, offline
```

`guard-check` runs the guard on built-in pairs of answers whose right verdict is known because
of how they were made: equivalent rewrites (the same fact in another written or spoken form, a
list turned into a sentence, a link left out) that must pass, and real changes (another number,
a dropped step or warning, a swapped name) that must be caught. Nobody labels anything. It
prints, for the rules, the model and both together, the false alarms, the misses and the failed
calls. It measures the guard on these pairs with your model only. The rules alone show 0 false
alarms on them by design: a test enforces it on pairs written alongside the rules. That is a
design constraint, not a measured rate; on real answers the rules do give false alarms (see
[limits.md](limits.md)).

### Voice-prompt addendum

`--addendum FILE` on `run` and `compare` writes the suggested voice-prompt lines as `- line`
entries, most frequent first, each line counted once per turn and near-duplicates merged (lines
that share most of their words). A general line is dropped when a more specific line that covers
it is there (the speakability judge's "plain spoken sentences only: no markdown, ..." goes when
the markdown line is present). For `compare` the lines are the ones still suggested for the
after log.

## Log format

One JSON message per line: `conversation_id`, `role` (`user` or `assistant`),
`text`; optional `timestamp`, `language`, `elements`. See `examples/sample.jsonl`. A log in
another format is converted with `speakeval import` (next section).

## Importing a log

```bash
uv run speakeval import INPUT --out FILE.jsonl [--format auto|openai|transcript|csv|jsonl]
    [--col-conversation NAME] [--col-role NAME] [--col-text NAME] [--col-timestamp NAME]
    [--redact] [--sample N [--seed S]]
```

It is offline and deterministic. The output passes `speakeval validate`. Exit 0 on success, 2 on
bad input; an error names the file and the line, row or item, and what was expected. The file
must be UTF-8 (a byte order mark is fine), and may use LF, CRLF or CR line ends.

| Format | Reads |
| --- | --- |
| `openai` | A JSON array of messages (one conversation), an object with `"messages"`, an array of such objects, or JSONL of any of these (one conversation, one list of messages or one message per line). Roles `user`, `assistant`, `system`, `tool`, `developer`; `content` as a string or a list of parts (text parts are kept, images and calls dropped and counted). A `"conversations"` list of messages (ShareGPT's `from`/`value`) also works. |
| `jsonl` | One message object per line, grouped by a conversation id field. Keeps `timestamp`, `language` and `elements`; other fields are dropped. |
| `transcript` | Plain text with `User:` / `Assistant:` style labels. |
| `csv` | One message per row, with a header row. |

`--format auto` (the default) decides from the content and prints which format it found. With
`--col-*` and no `--format`, the format is `csv`.

Roles. `human`, `customer`, `client`, `caller`, `visitor` are the user; `ai`, `bot`, `agent`,
`model`, `chatbot` are the assistant. `system`, `developer` and `tool` (also `function`) messages are
left out and counted; so are messages with empty text. A role the importer does not know is an
error, not a guess. Parts of one message are joined with a newline.

Transcripts. A line that starts with a known label starts a message (`User`, `Human`,
`Customer`, `Client`, `Q`; `Assistant`, `AI`, `Bot`, `Agent`, `A`; `System`, `Tool`), in any
case, plain or in bold, optionally after a `[10:32]` time (kept as the timestamp). Other
`Word:` lines are part of the message, as are the lines and blank lines after a label. Text
before the first label is ignored and counted. Conversations are separated by a line of three
or more `-`, `=`, `*` or `_`, or by two or more blank lines (a rule inside an answer, followed by
more text, is not a separator); when the file has no such rule and writes each conversation on
consecutive lines (a paragraph with two labels in it), one blank line separates them. Rules
and blank lines inside a code fence are not separators. This is a guess from layout: when a
conversation is split in the wrong place, put a `---` line between conversations.

CSV. The delimiter (`,` `;` tab or `|`) is read from the header. Columns are found by their
usual names: conversation (`conversation_id`, `session_id`, `chat_id`, `thread_id`, `ticket`,
...), role (`role`, `speaker`, `sender`, `author`, `from`), text (`text`, `content`, `message`,
`body`, `utterance`) and timestamp (`timestamp`, `time`, `created_at`, `sent_at`, ...). A bare `id` is not taken as a
conversation id (it may identify the message). `--col-*` names a column by its header or its
1-based number. Without a conversation column every row is one conversation (a warning says so);
an empty conversation cell is an error. Quoted fields may hold newlines, quotes and
delimiters.

Ids. A conversation without an id gets `conv-0001`, numbered by its position in the input, so
the ids are the same on every run and with or without `--sample`. An id used by two
conversations gets a numeric suffix (a warning says so).

Text is kept as it is: HTML and markdown stay, because the metrics read them. Only line ends are
normalised to LF, and an unpaired surrogate becomes U+FFFD.

Warnings, printed with the summary and never an error: an assistant-only export (no user
messages: `interruption_robustness` needs the user text and `compare` pairs turns on it), some
conversations with no user message, no assistant message, content parts dropped, transcript
lines outside any message, repeated ids.

`--sample N` keeps at most N conversations, chosen by a hash of `--seed` (default 0) and the
conversation id, so the same input, N and seed give the same ones, whatever the input order;
they are written in input order. The skipped and empty counts describe the whole input.

`--redact` replaces emails, phone numbers, identifiers of 12 or more characters with a digit (or 9
or more digits) and card-like numbers (13 to 19 digits, in one run or in groups of four) with
`[email]`, `[phone]`, `[id]` and `[card]`, in the message text and in `elements`, before anything is
written, and prints a count per kind. A conversation id that holds one of these is replaced by a
generated one. It is the redaction `--allow-remote` applies before text goes to a remote model
(`llm.redact`), plus the card rule. **It is heuristic and not a privacy guarantee.** It
errs towards removing too much, yet it misses names, addresses, order details, unusual number
formats and anything said in words, and it has no checksum for cards. Read the output before
you share it.

## Licence

Apache-2.0. Two judge prompts are vendored from ServiceNow/eva (MIT); see
`THIRD_PARTY_NOTICES`. This project is independent and not endorsed by
ServiceNow.
