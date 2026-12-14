# Vendored prompt notes

Both templates render offline with `str.format()` on plain text turns
(`speakability_eval.templates`). Tests check that no placeholder is left.

## Inputs

| Template | Placeholders | Plain-text value |
|---|---|---|
| conciseness | `conversation_turns` | turns as `Turn N:` plus `- role: text` lines |
| | `interruption_tags_reference` | "No interruptions in this data." |
| | `language_guidance` | empty string |
| speakability | `assistant_turns_formatted` | `Turn N: <assistant text>` blocks |
| | `language_guidance` | empty string |

The upstream turn layout is not specified in the two entries read, so the
layout above is this project's choice. When the judge metrics run (`speakeval run --judge`),
`templates.text_turn` builds each turn from a scored turn: the user text (if any) and the
merged assistant text, under the report's own turn id, so ratings match back by id. A
conversation is one call; when it is split or sampled, the prompt shows only the turns in
that call and the "final turn" wrap-up allowance applies to the last turn shown.

## Expected judge output (JSON array, one entry per turn_id)

- conciseness: `{turn_id, explanation, failure_modes[], rating}`; rating 1, 2 or
  3, or null for a turn with no assistant text. Rating 3 or null needs an empty
  `failure_modes`. Modes: `verbosity_or_filler`, `excess_information_density`,
  `over_enumeration_or_list_exhaustion`, `contextually_disproportionate_detail`.
- speakability: `{turn_id, explanation, rating}`; rating 0 (any violation) or 1.
  Violations: markdown, other formatting such as JSON, missing spaces, emojis,
  glosses.

## Assumptions about audio or speech-only input

- Conciseness frames the data as "a voice conversation" and "what the assistant
  said". With saved chat text this is a framing mismatch, not a blocker.
- Conciseness expects `tool_call` and `tool_response` entries and explains
  multi-part turns by tool use or user interruption. Plain logs have neither.
- The interruption tag block assumes speech-overlap annotation; we pass a
  "no interruptions" line. The "do not penalise truncation" rule is then inert.
- The end-of-call wrap-up exception needs the last turn to be identifiable; a
  log that is cut mid-conversation may be judged too strictly or leniently.
- Phonetic code spelling and spoken-number allowances assume text meant to be
  spoken. Chat answers that show codes in text may be penalised for being long
  when read aloud, which is the intended signal.
- Speakability talks about TTS but only inspects text; it has no audio
  dependency. It assumes assistant text is what would be sent to TTS.
- Both judges reply with explanations in English. English only in v1.
- Both depend on `language_guidance`; an empty value is untested upstream.
