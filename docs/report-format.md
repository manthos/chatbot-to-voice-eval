# Report format

`run --out` and `compare --out` write a JSON report; `guard-check --out` writes a third. This page
lists the fields of the first two. Every report carries `tool`, `version` and `notice` ("Scores
are diagnostic and not validated against human listeners."). A share is a number from 0 to 1.
A field marked "null" is `null` unless `--judge` ran.

## `run` report

| Field | Meaning |
| --- | --- |
| `input` | the log that was scored |
| `config` | the settings used (`run`, `judge`, `spoken_duration`, `interruption_robustness`, `llm`, `metrics`, `weights`, `thresholds`) |
| `metrics` | the metrics that ran: `id`, `version`, `kind` (`rule`, `simulation`, `judge`) |
| `judge` | null, or the model, endpoint type, calls, cache hits, failures and their reasons, retries, sampling and warnings |
| `summary` | the run as a whole (below) |
| `worst_turns` | flagged turns, worst first: `conversation_id`, `turn_id`, `min_metric_score`, `flagged_metrics`, `score`, `flag_reasons`, `flags`, `excerpt` |
| `suggested_voice_prompt` | the voice-prompt lines, most frequent first: `line`, `turns` (distinct turns that had it), and for merged lines `similar_lines`, `covers` or `combines` |
| `turns` | one entry per assistant turn (below) |

`summary`:

| Field | Meaning |
| --- | --- |
| `conversations`, `turns`, `scored_turns` | counts |
| `flagged_turns`, `flagged_share` | turns flagged by a rule or simulation metric, read without judges; deterministic |
| `with_judges` | null, or the same counts with the judge metrics and verdicts added |
| `max_share_flagged` | the allowed share (default 0.25) |
| `passed`, `decided_by`, `fail_reasons` | the gate: passed when the deciding share is at most `max_share_flagged`; `decided_by` is `without_judges` unless `run.judges_decide_exit` is set |
| `per_metric` | per metric id: `n`, `mean`, `median`, `p10`, `p25`, `min`, `flagged`, `share_flagged`, `threshold`, `weight` (judge metrics also `unscored`) |
| `turn_scores` | distribution of the secondary turn score (it never flags or passes a turn) |
| `spoken_seconds` | distribution of the estimated spoken seconds: `n`, `total`, `mean`, `median`, `p75`, `p90`, `max`, `min` |
| `interruption` | shares and distributions of `interruption_robustness`, with its own notice |

Each entry of `turns`: `conversation_id`, `turn_id` (position among answered turns), `source_lines`
(lines of the log), `user_text`, `text` (the merged answer), `message_spans`, `flagged`,
`flagged_metrics`, `flag_reasons`, the same three with judges (`flagged_with_judges`,
`judge_flagged_metrics`, `judge_flag_reasons`), `judge_unscored` (why a judge did not score it),
`min_metric_score`, `score`, and `metrics`: per metric id, `score` (0 to 1, 1 best), `flags`,
`evidence` (character offsets `start` and `end` into `text`, the quoted `text` and a `label`),
`suggested_fix` and `details` (words and seconds for `spoken_duration`; facts, cuts and risks for
`interruption_robustness`).

## `compare` report

| Field | Meaning |
| --- | --- |
| `inputs` | the `before` and `after` log names |
| `compare_notice` | one run on each side shows no causal effect |
| `config`, `judging` | the shared settings; whether `--judge` ran |
| `pairing` | `before_turns`, `after_turns`, `paired`, and the turns left out: `unmatched_before`, `unmatched_after`, `mismatched_user_text` |
| `runs` | `before` and `after`: each log's own summary, all its turns |
| `flagged_turns` | overall counts over the paired turns, without judges (below) |
| `flagged_turns_with_judges` | null, or the same with the judge metrics |
| `per_metric` | the same counts for each metric, plus `kind`, `threshold`, `median_score_before`, `median_score_after` |
| `spoken_seconds` | paired distributions before and after, their `delta`, and `turns_shorter`, `turns_longer`, `turns_same` |
| `newly_flagged_turns` | turns flagged after and not before (`only_with_judges` marks one flagged only by a judge) |
| `fixed_turns` | turns where a metric went from flagged to clean and the guard rules suspect no fact change (see below) |
| `fixed_with_fact_change_turns` | the same, when the guard rules suspect a changed fact |
| `fixed_with_fact_change_turns_with_judges` | null, or those fixed in the with-judges view that a rule or the model suspects |
| `correctness_guard` | pairs by status (`ok`, `undetermined`, `suspected`, `identical`), `suspected_by`, `findings_by_kind`, `link_changes`, `model_checked`, `model_unchecked`, and `turns`: every suspected or undetermined pair with its findings and excerpts |
| `warnings` | for example few paired turns |
| `judge` | null, or the judge summaries of each side and of the fact check |
| `suggested_voice_prompt` | the lines still suggested for the after log (`suggested_voice_prompt_source` is `after`) |

Counts in `flagged_turns`, `per_metric` and the with-judges block: `paired_turns`,
`flagged_before`, `flagged_after` (newly flagged turns included), `share_before`, `share_after`,
`delta` (after minus before; negative is fewer flags, but it counts a fix with a suspected fact
change as an improvement), `fixed` (no longer flagged, no fact change suspected),
`fixed_with_fact_change`, `newly_flagged`, `unchanged`, `unchanged_flagged`, and for the overall
block `not_comparable`. `fixed + fixed_with_fact_change + unchanged_flagged = flagged_before`.

Entries of `fixed_turns` and `fixed_with_fact_change_turns`: `conversation_id`, `turn_id`,
`user_text`, `metrics` (the metrics whose flag changed, each with `score_before`, `score_after`,
`became` and `flags_after`), `before_excerpt`, `after_excerpt`, `guard` and `still_flagged`.
**These lists hold every turn where at least one metric became clean, so a turn can be listed
while another metric still flags it.** `still_flagged` says so: true when the turn is flagged
overall after the change (in the view the list belongs to). The counts above are not affected;
only turns that are no longer flagged by any metric count as `fixed`.

## Notes

- Excerpts and findings quote the answers: keep reports private.
- `guard-check --out` holds `pairs`, `equivalent_pairs`, `changed_pairs`, `views` (false alarms,
  misses and failures for `rules` and, with a model, `model` and `rules_and_model`), `judge` (the
  model's call counts, null with `--rules-only`) and `results` (every pair with its verdicts).
