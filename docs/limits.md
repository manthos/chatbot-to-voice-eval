# What the score does not capture

The scores of `speakeval` say how an answer reads when it is spoken. They are diagnostic and not
validated against human listeners. This page lists what they leave out, so a good number is not
read as more than it is.

## Correctness against a source

No metric compares an answer with a source of truth (a knowledge base, a policy, a database). An
answer can score well and be wrong, and an answer can be wrong both before and after a change.

In the demo's held-out answers, for example, the question about changing a technician visit
tomorrow morning is answered "free" both times, while the knowledge file says a change inside 24
hours costs $25. The voice score is the same for a right and for a wrong answer, and the
correctness guard compares the two answers with each other, so it sees no change and cannot see
that both are wrong. The same holds for a number that is wrong in both.

## Dropped or invented information

A shorter answer is often a speakable one, and some of that is lost information. A voice score
that improves because a warning, a step or a consequence was dropped is not an improvement. That
is why `compare` has the correctness guard and why it shows the after result in three parts:
still flagged, no longer flagged with a suspected fact change, and no longer flagged with none
suspected. Only the last part is a clean improvement.

The opposite also happens: an answer can gain information that is not in the source (an invented
menu path, an invented time). The guard reports a new number, time, date, code, negation or
condition as `appeared`, but it cannot tell an invented fact from a true one, and it does not read
other new content at all.

## The guard's false alarms and misses

The guard is a set of English regular-expression rules, not a reader.

- False alarms: a reworded fact it cannot match is reported as a change. In the demo's held-out
  pairs, "nothing" answered by "no cost" and "without any charge" is flagged as a negation that
  disappeared and two that appeared, and a rewritten warning can be flagged as a lost one. A
  closing offer that carries an instruction ("If you'd like to proceed, you can cancel in the
  app") still counts as a condition, so losing it is reported.
- Misses: it compares only numbers, times, dates, codes, negations and conditions. A lost or
  invented step, name, place, direction or item, and a yes turned into a no without a negation
  word, go unseen without `--judge`. `guard-check --rules-only` runs synthetic pairs and reports
  7 misses out of 28 real changes. Its "0 false alarms" is a design constraint, enforced by a test
  on equivalent pairs written alongside the rules, not a measured rate: on real answers the rules
  do give false alarms (see above).
- A value present in both answers is neither missing nor new, however many times each says it.
  So one of two mentions of the 24-hour limit can be dropped without a finding. And when a new
  total equals another amount already in the answer, the change shows only as the old total
  missing: a fee of $40 that becomes the monthly $10 is reported as "$40 is missing", not as a
  change to $10.
- A fact kept in the answer but moved or attached to something else can pass.
- Number words are read in plain forms ("twenty-five", "two thousand and six"), not "a couple"
  or "dozens". `one` alone and ordinals are ignored, a fraction is read only as digits (`1/2`),
  "pounds" is a weight and not money, and a slash date without a year is read as a fraction.
  Counts are not compared. Equivalence across systems (km and miles) is recognised only within
  10%.
- A negation or condition is matched by shared words, so a flip that keeps one negation
  elsewhere in the same context can pass, and a rewording can be flagged.

A model check (`compare --judge`) adds suspicion for what the rules cannot read. It is one small
model's opinion, not validated against human reviewers or other models, and it can invent or miss
a change. The code checks catch invented quotes, links, and values or words that are in the other
answer; they cannot catch an invented change whose quotes are real and whose words differ (a
reworded sentence quoted whole). Redaction before `--allow-remote` is as heuristic here as for
the other judges, and the cache can hold fragments of both answers.

The guard was adjusted after seeing the held-out results. Two kinds of false alarm found there
were removed: a closing offer or pleasantry ("if you have any other questions", "if you'd like
help with that") read as a condition, and a value said fewer times than before read as missing.
No other rule of the guard was changed, and no voice metric, threshold or addendum text. The
guard's figures on those 30 held-out questions are therefore not an independent test of the
guard, and the vocabulary of the closing-offer rule fits those answers better than others. Other
false alarms seen there were left alone. New held-out questions are needed for an independent
test.

### Rules and model on synthetic pairs

| view | false alarms | misses | failed checks |
|---|---|---|---|
| rules only | 0/24 | 7/28 | 0 |
| model alone | 0/24 | 1/27 | 1 |
| rules + model | 0/24 | 0/28 | 0 |

- One model (qwen3-judge, a 4B model served by Ollama), one run, 52 synthetic pairs written
  alongside the rules and used to develop the guard. This is a development set, not an
  independent measurement.
- The rules miss names, places, directions, items, plain reversals and dropped steps; the model
  covers these on these pairs.
- No real conversations and no human review.
- Neither view checks an answer against a source: both answers can be wrong in the same way.

## Interruption robustness

`interruption_robustness` reads the last user question. A condition that only restates the
user's premise is recognised by word overlap and only for plain wording; a premise restated in
other words, or irregular forms ("paid" and "pay"), can still be charged. Several questions in one
message (joined by "and", or without a question mark) are not matched to one expected answer:
the answer is left unidentified rather than guessed, so a late answer to one of them is not
charged.

`interruption_robustness` is made of English regular-expression heuristics. Imperative verbs and
warning, condition and negation words are fixed lists. A far-away warning cannot be tied to its
step, so the cut is undetermined. Only yes/no answers are checked against later conditions,
negations and reversals, and with the rules alone many of those cuts stay undetermined. A warning
or reversal is taken to run to the end of its sentence. The stop lag and the cut points are
assumptions, not measured listener behaviour.

The restated-condition rule, the agreeing-negation rule after "No", the event dates, the
several-questions rule and the label rule for names were tuned on the false alarms of one run
over the demo's dev answers (`examples/support/dev.jsonl` replayed), not on the held-out answers.
Tests use other wordings, but the rules may still fit that set better than others. Word overlap
misses a premise restated with other words and irregular forms; "don't" makes a clause a
warning, not a condition; several questions joined without "and" or a question mark count as
one; an agreeing negation after "No" is assumed from its position, not its meaning.

## Rule metrics and scoring

The rule metrics are English regular-expression heuristics. Known gaps: a bare `a[1]` reads as a
citation marker; identifiers are guessed from letter/digit mix (`2024q3-report` is flagged,
`1234 5678` with a space is not); an enumeration is detected only when it has six or more items of
three words or fewer; visual wording is a fixed phrase list.

`numbers_dates_units` reads any `digits-digits` as a range (so a score such as `3-2` is flagged),
flags `05/01/2026` however it is meant, recognises single-letter units only when glued to the
number (`5m`, not `5 m`), and ignores ambiguous words such as `5 in`.

Penalties do not scale with answer length, so one emoji costs the same in 10 words as in 200. The
turn mean is diluted by metrics that did not fire, which is why it decides nothing; the
per-metric threshold (0.75 by default) is a judgement call.

Spoken-word counts and seconds are an estimate: no pronunciation, pauses, abbreviations read as
words, or language other than English. Sentence splitting is a regex and knows only a few
abbreviations.

## No human validation

No listening study was run. The thresholds and the penalties were chosen by inspection. The judge ratings are one small model's reading of prompts written for live voice
agents, not comparable across models, and the wrong-takeaway and fact-check models are not
validated against people. A flagged share is a count of rule hits, not a measure of how well
listeners understand.

The vendored judge prompts assume voice framing, tool entries and interruption tags (see
[prompt-notes.md](prompt-notes.md)), and the turn layout fed to them is this project's choice,
not upstream's. The truncation check is a heuristic on the server's token count, and a split or
sampled conversation shows the model fewer turns than the prompt assumes. The wrong-takeaway
judge is one small model's opinion at temperature 0, and its severity is the model's. Redaction
is heuristic, so `--allow-remote` can still send identifying text it did not recognise, and the
cache can hold fragments of judged answers.

## Text simulation only

There is no audio, no live agent and no real interruption. `interruption_robustness` simulates a
listener cutting the voice off at fixed points of the text, with an assumed stop lag. Spoken
seconds are words over an assumed speaking rate, with no pauses or pronunciation. `replay`
answers each question alone with a plain model, not the user's own agent, so the demo's answers
are that model's, and one replay on each side cannot separate a change of the agent from the
model's own variation.

`compare` pairs by position and user text only. If the after agent answers with a different
number of messages per turn, or a later user message depended on an earlier answer, pairs can
drift or be unmatched; the report lists them but cannot repair them. One run per side cannot tell
a change of the agent from the model's own variation.

`replay` answers each question alone (plus the history of its own conversation) at temperature 0
with one model. The addendum is given to it as text; whether a voice stack follows the same lines
is not tested. With 30 paired turns a share moves in steps of about 3 points. `--allow-remote`
redacts the system message and the knowledge base as well, so a knowledge base with emails or
phone numbers would reach the model as placeholders.

## Importing logs

`import` reads only what its three formats say. It does not know a vendor's export layout beyond
the shapes listed in [design.md](design.md#import) (no ChatGPT `mapping` export, no wide CSV with
one column per speaker), and a text label outside its label list is not a label. Conversation
boundaries in a transcript are a guess from layout. Redaction is heuristic and not a privacy
guarantee: it does not touch names, addresses or free-text details, and it has no card checksum.
Content parts other than text are dropped, and a message that was only an image is counted as
empty. Tool calls and results are skipped, so a turn that was only a tool call is absent. The
`jsonl` reader drops fields it does not know. Role words are English only.

## English only

The rules, the word lists (warnings, conditions, negations, spoken numbers, dates and units), the
sentence splitter and the vendored judge prompts are written for English. Other languages are not
supported, and results on them mean nothing.
