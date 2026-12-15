# chatbot-to-voice-eval

An offline command-line tool that scores saved chatbot or text-agent answers for
speakability, so you can see what may go wrong before the agent becomes a voice agent.
You give it a log of conversations; you get per-turn scores, a report and a suggested
voice-prompt addendum.

It does no audio work and never calls your live agent. It makes no network call unless you
ask for a model (`--judge`, `replay`, `guard-check` without `--rules-only`), and then only to a
local one. Only `--allow-remote` sends text off your machine.

**Scores are diagnostic and not validated against human listeners.**

## Why check before adding voice

You have a text agent that works, and now you want it to talk. Adding speech on top is often not enough: text written to be read can sound unnatural and can be misunderstood when heard.

| Fine on screen | The problem when spoken |
|---|---|
| "**Steps:** 1. Unplug the router. … See https://example.com/help/reset?id=8841" | Markup, list numbers and the link may be read out as symbols, or silently dropped |
| "Yes, you can return it, but only if it is unopened." | A listener who interrupts after "Yes, you can" misses the condition |
| "Your appointment is on 05/01/2026 at 14:30." | May 1 or January 5? The voice has to pick one |
| Half a minute of detail in reply to a simple question | A listener cannot skim |

Run this tool on your saved answers for a first look at which answers are likely to be hard to follow when spoken: which answers to worry about, why, and which lines to try adding to your system prompt. Then compare before and after, including whether facts changed along the way. It is a starting point, not a replacement for testing with real voice and real listeners. It reads its own JSONL format, and `speakeval import` converts an OpenAI-style export, a plain-text transcript or a CSV into it (see [Your own logs](#your-own-logs)).

## Install

Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/manthos/chatbot-to-voice-eval && cd chatbot-to-voice-eval
uv sync
uv sync --extra chart      # only for `speakeval chart`
```

The repository and the distribution are `chatbot-to-voice-eval`, the Python package is
`speakability_eval`, and the command is `speakeval`.

## Quickstart

Everything here runs on the files in `examples/`, offline, with no model.

```bash
uv run speakeval validate examples/sample.jsonl
uv run speakeval run examples/sample.jsonl --out reports/run.json --addendum reports/addendum.txt   # exits 1 here: too many turns flagged
uv run speakeval compare examples/before.jsonl examples/after.jsonl --out reports/cmp.json
uv run speakeval export-replay examples/before.jsonl --out reports/questions.jsonl
uv run speakeval guard-check --rules-only
uv run speakeval chart reports/cmp.json --out reports/chart.png --answering-model example
```

`run` prints a summary and exits 0 when at most 25% of turns are flagged, 1 when more than 25%
are, and 2 on bad input. A turn is flagged when any metric scores under its threshold (default
0.75). The 25% is a judgement call, not a standard: set `max_share_flagged` in a config
(`examples/run.toml` lists every key) for your own data.
`reports/addendum.txt` holds the suggested lines to add to a voice prompt. A log is JSONL, one
message per line: `conversation_id`, `role` (`user` or `assistant`), `text`, and optionally
`timestamp`, `language`, `elements`.

## With a model (optional)

The judges and `guard-check` can use a model; by default a local one, and nothing leaves your machine.
Install [Ollama](https://ollama.com) and make sure it is running (`ollama serve`, or the background
service most installs start; check with `curl http://localhost:11434/api/version`). Then:

```bash
ollama pull qwen3:4b-instruct
printf 'FROM qwen3:4b-instruct\nPARAMETER num_ctx 8192\n' > Modelfile
ollama create qwen3-judge -f Modelfile
uv run speakeval run examples/sample.jsonl --judge --config examples/judge.toml
```

- The conciseness prompt needs more than Ollama's default context window, so the larger one (the Modelfile) matters.
- The first call is slow while the model loads.
- On a CPU, a few answers take minutes, not seconds.
- `qwen3:4b` always thinks, so use the instruct tag.

Details and the config keys are in [docs/details.md](docs/details.md#judges---judge-off-by-default).

## Privacy and your data

By default everything runs on your machine. The tool reads your log files, scores them with rules, and, if you add `--judge`, asks a model served locally (Ollama by default). Nothing is uploaded, and the project does not collect or host anyone's logs.

Three things to know:

- **Remote models.** A judge on a non-local endpoint needs `--allow-remote`. Answers then leave your machine, after heuristic redaction of emails, phone numbers and long identifiers. Redaction is not a privacy guarantee. Use only data you are allowed to send.
- **Reports and cache.** Reports and the judge cache (`.speakeval-cache/`) quote answer text. Treat them as sensitive and keep them out of git (the default `.gitignore` already does).
- **Sharing a log** (for an issue, or to help improve the importers): run `speakeval import --redact`, read the output yourself, and share only if you own the data and are allowed to. Redaction misses names and unusual formats. If in doubt, share only the metric scores, which contain no text.

Contributions of real logs are welcome only in this form. The project offers no upload service.

**Responsibility.** You are responsible for the data you run this tool on, for any model or service you send it to, and for complying with the laws, contracts and policies that apply to your logs. The tool is provided "as is" under the Apache-2.0 licence, without warranty. Its scores and redaction are heuristic, and its authors and contributors are not responsible for how it is used, for data you share or send, or for decisions made from its output.

## Your own logs

`speakeval import` converts a log from another format to the JSONL the other commands read. It
runs offline, works out the format from the content and says which one it found. System, developer
and tool messages and messages with no text are left out and counted; HTML and markdown in the
text are kept, since the metrics read them.

```bash
# OpenAI-style messages: a JSON array, an object with "messages", or JSONL of either
uv run speakeval import examples/import/openai-chat.json --out reports/chat.jsonl
# a plain-text transcript: "User:" / "Assistant:" lines, conversations split by --- or blank lines
uv run speakeval import examples/import/transcript.txt --out reports/transcript.jsonl
# a CSV with one message per row (columns found by name, or --col-conversation/--col-role/--col-text)
uv run speakeval import examples/import/support.csv --out reports/support.jsonl
uv run speakeval validate reports/support.jsonl
uv run speakeval run reports/support.jsonl
```

`examples/import/` also has a messy file for each format. Add `--redact` to replace emails, phone
numbers, long identifiers and card-like numbers before writing (with a count of each), and
`--sample 20 --seed 1` to keep 20 conversations. **Redaction is heuristic and not a privacy
guarantee: read the output before you share it.** See [CONTRIBUTING.md](CONTRIBUTING.md) for
sharing a log without private data, and [docs/details.md](docs/details.md#importing-a-log) for
the rules.

## Metrics

| Metric | Kind | What it flags |
| --- | --- | --- |
| `markup` | rule | markdown, HTML, JSON, code fences, emoji and symbols a voice would read badly |
| `urls_and_codes` | rule | URLs, email addresses, long codes and identifiers |
| `structure` | rule | bullet and numbered lists, tables, long enumerations |
| `visual_references` | rule | "see below", "the table above", "click here" |
| `rich_elements` | rule | cards, buttons, links and images |
| `numbers_dates_units` | rule | ISO and slash dates, ranges, 24-hour times, unit abbreviations, long numbers |
| `spoken_duration` | rule | answers and sentences that take too long to say |
| `interruption_robustness` | simulation | what a listener takes away if the voice is cut off (a yes before its condition, an action before its warning) |
| `conciseness_judge`, `speakability_judge` | model, `--judge` only | two prompts vendored unchanged from EVA-Bench, run by a local model by default |

Rules are English-only regex heuristics. Details, config keys and the judges are in
[docs/details.md](docs/details.md).

## Before and after

`compare` scores two logs with one config, pairs the turns, and reports the flagged share
before and after. Next to it, a correctness guard checks the pair for numbers, times, dates,
codes, negations and conditions that disappeared or changed, so a rewrite that "fixes"
speakability by dropping facts is less likely to look like a win when what it drops is a number,
time, date, code, negation or condition. A turn the guard suspects is counted apart, never as a
clean fix.

![Flagged share before and after on 30 held-out questions](docs/images/before-after.png)

On synthetic pairs the model check catches what the rules miss (names, places, directions); see the [limits](docs/limits.md#rules-and-model-on-synthetic-pairs) for how far that can be trusted.

## What the demo found

`examples/support/` holds an invented knowledge base, a plain text-chat support prompt and 30
held-out questions. A 4B model (`qwen3:4b-instruct`, local) answered them, then answered them
again with the voice-prompt lines the tool suggested from a separate set of dev questions
added to its system message.

Without the lines, 11 of 30 answers were flagged. With them, 2 were, but for 8 of the 9 that
stopped being flagged the guard rules suspect a changed fact (suspected, not confirmed: some are
real losses, for example a dropped 10-character password minimum, and some are dropped side
remarks). One example: asked what it would
cost to cancel with 4 months left on a contract, where the fee is $10 for each remaining
month, the first run said $40; the second said "it would cost $10". The answer got shorter and
easier to say, and the amount was wrong. `interruption_robustness` flagged none of these answers
on either side, so this demo says nothing about it.

This is one run on each side with one small model: it shows no causal effect, the guard's
rules were adjusted after these results were seen, and 30 turns is few. It is an illustration
of why the guard exists, not a measurement of the addendum. The commands are in
[docs/before-after-demo.md](docs/before-after-demo.md).

## Limits

The scores say how an answer reads when spoken; they do not check it against a source, and
they are not validated against human listeners. See [docs/limits.md](docs/limits.md). How the
scoring, the guard and the commands work, and why, is in [docs/design.md](docs/design.md).

## Credits and related work

No endorsement by or affiliation with the authors of the works listed here is implied.

- [EVA-Bench](https://github.com/ServiceNow/eva) (arXiv 2605.13841, MIT): the two judge
  prompts (`conciseness`, `speakability`) are vendored unchanged from it; see
  `THIRD_PARTY_NOTICES`. EVA-Bench evaluates live voice agents; this tool is complementary and
  works on saved text.
- NAVER LABS Europe, "Ready to Speak" (arXiv 2609.01246): related work on adapting text answers
  for speech.
- [ai-voice-agent-lab](https://github.com/manthos/ai-voice-agent-lab): a companion project.

## Licence

Apache-2.0 for the code (`LICENSE`); vendored prompts under the MIT licence
(`THIRD_PARTY_NOTICES`).
