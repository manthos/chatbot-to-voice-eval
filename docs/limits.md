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

A model check (`compare --judge`) adds suspicion for what the rules cannot read. It is one small
model's opinion and can invent or miss a change.

The guard was adjusted after seeing the held-out results. Two kinds of false alarm found there
were removed: a closing offer or pleasantry ("if you have any other questions", "if you'd like
help with that") read as a condition, and a value said fewer times than before read as missing.
No other rule of the guard was changed, and no voice metric, threshold or addendum text. The
guard's figures on those 30 held-out questions are no longer an independent test of the guard:
new held-out questions are needed for one.

## Restated and compound questions

`interruption_robustness` reads the last user question. A condition that only restates the
user's premise is recognised by word overlap and only for plain wording; a premise restated in
other words, or irregular forms ("paid" and "pay"), can still be charged. Several questions in one
message (joined by "and", or without a question mark) are not matched to one expected answer:
the answer is left unidentified rather than guessed, so a late answer to one of them is not
charged.

## No human validation

No listening study was run. The thresholds and the penalties were chosen by inspection. The judge ratings are one small model's reading of prompts written for live voice
agents, not comparable across models, and the wrong-takeaway and fact-check models are not
validated against people. A flagged share is a count of rule hits, not a measure of how well
listeners understand.

## Text simulation only

There is no audio, no live agent and no real interruption. `interruption_robustness` simulates a
listener cutting the voice off at fixed points of the text, with an assumed stop lag. Spoken
seconds are words over an assumed speaking rate, with no pauses or pronunciation. `replay`
answers each question alone with a plain model, not the user's own agent, so the demo's answers
are that model's, and one replay on each side cannot separate a change of the agent from the
model's own variation.

## English only

The rules, the word lists (warnings, conditions, negations, spoken numbers, dates and units), the
sentence splitter and the vendored judge prompts are written for English. Other languages are not
supported, and results on them mean nothing.
