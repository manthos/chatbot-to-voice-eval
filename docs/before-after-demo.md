# Before and after on real model answers

This walks through one experiment: does a voice-prompt addendum, written from the dev questions,
make the answers of a text-chat agent more speakable on questions it has not seen? The agent is
a model that answers from a small invented knowledge base (`examples/support/`). Nothing here
is audio, and the scores are diagnostic and not validated against human listeners.

## What is in `examples/support/`

| File | What it is |
|---|---|
| `system.txt` | an ordinary text-chat support agent prompt; it says nothing about format or length |
| `knowledge.txt` | one short invented knowledge base (Quillmere Home Internet), example domains only |
| `dev.jsonl` | 30 questions (`dev-01` to `dev-30`): the addendum is made from these |
| `heldout.jsonl` | 30 other questions (`heldout-01` to `heldout-30`): the chart is made from these |

The question files are in the `export-replay` format: `{"conversation_id", "user_messages"}`.
Every question can be answered from the knowledge file, and none is in both files. The files
contain nothing that the redaction for `--allow-remote` would change (no emails, phone numbers
or long identifiers).

## The rule

- The addendum comes only from the dev answers.
- The chart comes only from the held-out answers, one replay without the addendum and one with it.
- Do not run `run` or `compare` on the held-out answers to tune anything. If you change the
  prompt, the questions or the config after seeing held-out numbers, those questions are
  dev questions now and you need new held-out ones.
- The rules of the correctness guard were adjusted after the held-out results were seen (see
  [limits.md](limits.md)), so the guard's figures on these 30 questions are not an independent
  test of it. The flagged shares and the addendum were not changed.

## Setup

```bash
uv sync --extra chart      # matplotlib is optional; only `chart` needs it
mkdir -p runs              # git-ignored, like the cache
```

`answer.toml` selects the model that writes the answers (the `[llm]` keys are in
`src/speakability_eval/config.py`; a local Ollama server is the default). The system message
holds the knowledge base, so the prompt is about 1,300 tokens before the question and the
default window of 4096 is enough for `replay`; the judges need a larger one ([details.md](details.md#judges---judge-off-by-default), "Raise
Ollama's context size"). Set `context_tokens` to the server's real window.

```toml
# answer.toml
[llm]
model = "qwen3:4b-instruct"
context_tokens = 4096
```

The judge options are separate: `run` and `compare` use rules only unless you add `--judge` and
a `--config` of their own (see below). A remote endpoint needs `--allow-remote` on every command
that sends text to it.

## The commands

```bash
# 1. Replay the dev questions: answers without the addendum
uv run speakeval replay examples/support/dev.jsonl \
  --system examples/support/system.txt --knowledge examples/support/knowledge.txt \
  --config answer.toml --out runs/dev-before.jsonl

# 2. Score them and write the addendum (exit 1 only says some turns are flagged)
uv run speakeval run runs/dev-before.jsonl --addendum runs/addendum.txt --out runs/dev-run.json

# 3. Replay the held-out questions without the addendum
uv run speakeval replay examples/support/heldout.jsonl \
  --system examples/support/system.txt --knowledge examples/support/knowledge.txt \
  --config answer.toml --out runs/heldout-before.jsonl

# 4. Replay the held-out questions with the addendum, exactly as step 2 wrote it
uv run speakeval replay examples/support/heldout.jsonl \
  --system examples/support/system.txt --knowledge examples/support/knowledge.txt \
  --addendum runs/addendum.txt \
  --config answer.toml --out runs/heldout-after.jsonl

# 5. Compare the two held-out logs
uv run speakeval compare runs/heldout-before.jsonl runs/heldout-after.jsonl --out runs/compare.json

# 6. Chart the held-out result
uv run speakeval chart runs/compare.json --out runs/chart.png \
  --title "Fewer voice flags, but most come with a suspected fact change" \
  --note "Guard rules were adjusted after these results were seen."
```

`run` exits 1 when more than 25% of the turns are flagged (`max_share_flagged`), which is likely on plain chat answers.
It still writes the report and the addendum. In a script, do not stop on that exit code.

## What each step does

- `replay` sends each question to the model with one system message: `system.txt`, then
  `knowledge.txt` under `Knowledge base:`, then (with `--addendum`) the addendum file as it is,
  under one heading line. The tool adds nothing else, so the runs with and without the addendum
  differ only in that last part. Answers are generated at temperature 0, cached in
  `.speakeval-cache` (the cache can hold the answers; keep it private) and capped by
  `llm.max_calls` (default 200, retries included).
- It prints one line per conversation to stderr. When it stops (a failed call, the cap, a
  dead endpoint) it exits 1 and says how many questions are unanswered: run the same command
  again and it answers only those. Conversations are written only when complete.
- Next to each output it writes `FILE.meta.json` with the model and a fingerprint of the model,
  endpoint, reasoning effort and system message. Resuming with other settings, or into a file
  without that settings file, is refused: use a new `--out`, or delete both files.
- `run` reads the dev log with the default rule and simulation metrics. Pass the addendum file
  to `replay` untouched: do not edit, reorder or trim it, or the result no longer tests what the
  tool suggested.
- `compare` pairs the two held-out logs by conversation id and position; the user text is the
  same, so every turn pairs. It also reports the correctness guard: a turn that got shorter by
  losing a fact is not counted as fixed. Do not pass `--addendum` to `compare` in this
  experiment; its lines would come from the held-out answers.
- `chart` draws the flagged share before and after from `compare.json`: overall and per
  metric, with the after bar in three parts (still flagged; no longer flagged but the guard
  rules suspect a changed fact, hatched; no longer flagged with none suspected), the number
  of paired turns, the answering model (read from the two `.meta.json`
  files; `--answering-model NAME` overrides them), the judge model or "rules only", and that
  the scores are diagnostic and not validated. It does not recompute anything.

## With judges

Judges are optional and use their own model, set in a second config:

```bash
uv run speakeval run runs/dev-before.jsonl --judge --config judge.toml \
  --addendum runs/addendum.txt --out runs/dev-run.json
uv run speakeval compare runs/heldout-before.jsonl runs/heldout-after.jsonl \
  --judge --config judge.toml --out runs/compare.json
```

The chart then adds the "with judges" row and the judge metrics, and names the judge model.
The addendum then also contains the judges' lines, so keep the choice the same for both
`run` and `compare`. Ratings from different models or context windows are not comparable.

## Reading the result

- One replay on each side shows no causal effect: the model's own variation, and answers that
  take another course, are not separated from the addendum. At 30 paired turns a share moves in
  steps of about 3 points.
- The replayed turns are single questions, so nothing here says how the agent behaves across
  a conversation.
- The model that answers sees the addendum as an instruction in text. Whether a voice stack
  follows the same lines is not tested.
