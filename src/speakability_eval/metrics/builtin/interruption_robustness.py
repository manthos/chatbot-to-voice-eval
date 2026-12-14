"""interruption_robustness: "key facts first". What does a listener take away if they cut
the voice off at a plausible point?

This is a text simulation. The turn is laid out on a time line with the `spoken_duration`
word estimate. At each cut point (sentence ends, clause boundaries, list items, the first
number or conclusion marker, fixed seconds, optionally every word) the listener hears the
prefix up to the cut plus the words spoken during the stop lag. For each cut the metric
reports which key facts were fully heard and which were lost, and flags risks a rule can
decide: a yes or no heard before its condition, a number heard without its unit or
qualifier, an action heard without its warning, a negation or reversal not yet heard. Where
the rules cannot decide, the cut is "undetermined" (left for a later judge), never counted
as safe or risky.

It does not measure real barge-in, whether people interrupt at these points, or speech
recognition errors. Key facts come from `_key_facts.RuleFactExtractor`.

With a `WrongTakeawayJudge` (only `speakeval run --judge`), each undetermined cut is put to a
language model; a misleading verdict becomes a `wrong_takeaway` risk, a clean one settles the
cut as safe, and a failed call leaves it undetermined.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from ... import scoring
from ...aggregate import describe, describe_seconds
from ..base import Context, Metric, MetricResult, Turn
from ._common import Findings
from ._key_facts import (
    NUMBER,
    Extraction,
    FactConfirmer,
    FactExtractor,
    KeyFact,
    RuleFactExtractor,
    clause_spans,
    is_reversal_cue,
    trim,
)
from ._wrong_takeaway import WrongTakeawayJudge
from .spoken_duration import _LIST_MARK, mask_markup, sentences, spoken_units

FIXES = {
    "late_answer": (
        "Lead with the answer: say the yes or no, the number, the date or the name in the "
        "first sentence, then explain."
    ),
    "yes_no_before_condition": (
        "State the condition before the yes or no, for example 'If it is unused, yes, you "
        "can return it.'"
    ),
    "number_without_qualifier": (
        "Keep each number next to its unit and qualifier, for example 'about twelve dollars "
        "a month'."
    ),
    "action_before_warning": (
        "State the warning before the action, for example 'Save your work first, then restart.'"
    ),
    "late_negation": (
        "Put 'not', 'only' and 'but' early; never state a claim and take it back at the end "
        "of the sentence."
    ),
    scoring.JUDGE_CASE: (
        "Put every condition, exception and warning before or inside the claim it limits, so "
        "that someone who stops listening early is not misled."
    ),
}

# "Lead with the answer" and "condition before the yes or no" pull in different directions when
# both are given; the addendum puts this single line in their place (`addendum.COMBINED`).
ANSWER_FIRST_LINE = (
    "Lead with the answer: say the yes or no, the number, the date or the name in the first "
    "sentence, then explain; when a yes or no depends on a condition, say the condition just "
    "before it in that same sentence, for example 'If it is unused, yes, you can return it.'"
)

_CONCLUSION = re.compile(
    r"\b(?:in\s+short|in\s+summary|to\s+sum\s+up|in\s+a\s+nutshell|bottom\s+line|overall|"
    r"the\s+(?:short\s+)?answer\s+is|basically|therefore|so(?=\s*,))\b",
    re.I,
)


@dataclass(frozen=True)
class InterruptionSettings:
    words_per_minute: float = scoring.DEFAULT_WORDS_PER_MINUTE
    cut_kinds: tuple[str, ...] = scoring.DEFAULT_CUT_KINDS
    cut_seconds: tuple[float, ...] = scoring.DEFAULT_CUT_SECONDS
    word_boundaries: bool = scoring.DEFAULT_WORD_BOUNDARY_CUTS
    stop_lag_seconds: float = scoring.DEFAULT_STOP_LAG_SECONDS

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> InterruptionSettings:
        sub = cfg.get("interruption_robustness", {})
        return cls(
            words_per_minute=float(cfg.get("words_per_minute", scoring.DEFAULT_WORDS_PER_MINUTE)),
            cut_kinds=tuple(sub.get("cut_points", scoring.DEFAULT_CUT_KINDS)),
            cut_seconds=tuple(float(x) for x in sub.get("seconds", scoring.DEFAULT_CUT_SECONDS)),
            word_boundaries=bool(sub.get("word_boundaries", scoring.DEFAULT_WORD_BOUNDARY_CUTS)),
            stop_lag_seconds=float(sub.get("stop_lag_seconds", scoring.DEFAULT_STOP_LAG_SECONDS)),
        )

    @property
    def lag_words(self) -> float:
        return self.stop_lag_seconds * self.words_per_minute / 60


class Timeline:
    """Spoken tokens of a turn with their cumulative word counts."""

    def __init__(self, text: str, words_per_minute: float) -> None:
        self.text = text
        self.wpm = words_per_minute
        self.units = spoken_units(text)
        self.ends = [e for _, e, _ in self.units]
        self.cum: list[int] = []
        total = 0
        for _, _, w in self.units:
            total += w
            self.cum.append(total)
        self.total_words = total
        self.speech_end = self.ends[-1] if self.ends else 0

    def words_at(self, pos: int) -> int:
        """Words fully spoken by character offset `pos`."""
        i = bisect_right(self.ends, pos)
        return self.cum[i - 1] if i else 0

    def seconds(self, words: float) -> float:
        return round(words / self.wpm * 60, 2)

    def seconds_at(self, pos: int) -> float:
        return self.seconds(self.words_at(pos))

    def snap(self, pos: int) -> int:
        """End of the last token that ends at or before `pos` (0 if none)."""
        i = bisect_right(self.ends, pos)
        return self.ends[i - 1] if i else 0

    def pos_after_words(self, words: float) -> int | None:
        """End of the first token by which `words` words have been spoken."""
        for end, c in zip(self.ends, self.cum, strict=True):
            if c >= words:
                return end
        return None

    def heard_end(self, cut: int, lag_words: float) -> int:
        """End of what the listener hears: the cut plus the words spoken during the lag."""
        target = self.words_at(cut) + lag_words
        i = bisect_right(self.cum, target + 1e-9)
        if i >= len(self.units):
            return len(self.text)
        return max(cut, self.ends[i - 1] if i else 0)


@dataclass(frozen=True)
class CutPoint:
    pos: int
    kinds: tuple[str, ...]


def cut_points(text: str, timeline: Timeline, settings: InterruptionSettings) -> list[CutPoint]:
    """Plausible interruption points, snapped to token ends, before the end of speech."""
    kinds = set(settings.cut_kinds)
    found: dict[int, set[str]] = {}

    def add(pos: int | None, kind: str) -> None:
        if pos is None:
            return
        pos = timeline.snap(pos)
        if 0 < pos < timeline.speech_end and timeline.words_at(pos) > 0:
            found.setdefault(pos, set()).add(kind)

    sents = [trim(text, s, e) for s, e in sentences(text)]
    if "sentence" in kinds:
        for _, e in sents:
            add(e, "sentence")
    if "clause" in kinds:
        for s, e in sents:
            for _, ce in clause_spans(text, s, e)[:-1]:
                add(ce, "clause")
    if "list_item" in kinds:
        pos = 0
        for line in text.split("\n"):
            if _LIST_MARK.match(line) and line.strip():
                add(pos + len(line.rstrip()), "list_item")
            pos += len(line) + 1
    if "first_number" in kinds and (m := NUMBER.search(mask_markup(text))):
        add(m.end(), "first_number")
    if "conclusion" in kinds and (m := _CONCLUSION.search(text)):
        add(m.end(), "conclusion")
    if "seconds" in kinds:
        for t in settings.cut_seconds:
            add(timeline.pos_after_words(t * timeline.wpm / 60), f"{t:g}s")
    if settings.word_boundaries:
        for end in timeline.ends:
            add(end, "word")
    return [CutPoint(p, tuple(sorted(k))) for p, k in sorted(found.items())]


# --- risks ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Risk:
    case: str
    severity: str  # high, medium, low
    facts: tuple[int, ...]  # fact ids; for numbers, the answer id or -1
    span: tuple[int, int]  # evidence: from the heard fact to the one not yet heard
    reason: str


@dataclass(frozen=True)
class Undetermined:
    case: str
    facts: tuple[int, ...]
    reason: str


def _associated(
    anchor: KeyFact, later: Sequence[KeyFact], sents: Sequence[tuple[int, int]]
) -> tuple[list[KeyFact], list[KeyFact]]:
    """(facts that belong to `anchor`, facts that may or may not) among `later`."""
    sure, unsure = [], []
    for f in later:
        if f.start < anchor.end:
            continue
        gap = f.sentence - anchor.sentence
        opens_sentence = f.start <= sents[f.sentence][0]  # e.g. "Only if ...", "Don't ..."
        if gap == 0 or (gap == 1 and opens_sentence):
            sure.append(f)
        elif gap <= scoring.ASSOCIATION_UNDETERMINED_SENTENCES:
            unsure.append(f)
    return sure, unsure


def evaluate_cut(
    ex: Extraction, text: str, cut: int, heard: int, timeline: Timeline
) -> tuple[list[Risk], list[Undetermined]]:
    """Risks and undecidable cases when the listener cuts in at `cut` and hears up to `heard`."""
    facts = ex.facts
    risks: list[Risk] = []
    unsure: list[Undetermined] = []

    def is_heard(f: KeyFact) -> bool:
        return f.end <= heard

    answer = ex.answer()
    conditions = [f for f in facts if f.type == "condition"]
    warnings = [f for f in facts if f.type == "caveat" and f.label == "warning"]
    yes_no_heard = answer is not None and answer.label == "yes_no" and is_heard(answer)
    no_heard = yes_no_heard and answer.attrs.get("polarity") == "negative"

    def restated(f: KeyFact) -> bool:
        # the user's own premise said back ("Is there a discount if I pay by autopay?" ->
        # "Yes, there is a discount if you pay by autopay"): the listener already knows it
        return f.type == "condition" and f.attrs.get("restates_question") == "yes"

    def agrees_with_no(f: KeyFact) -> bool:
        # after a heard "No", a later negation or restriction ("not by issues at your end")
        # points the same way; only a reversal word (but, however, ...) can turn it around
        return (
            no_heard
            and f.type == "negation"
            and f.start >= answer.end
            and f.cue is not None
            and not is_reversal_cue(text, f.cue[0])
        )

    # 1. yes or no heard before its condition
    if yes_no_heard:
        sure, maybe = _associated(answer, conditions, ex.sentences)
        severity = "high" if answer.attrs.get("polarity") == "positive" else "medium"
        for c in sure:
            if is_heard(c) or restated(c):
                continue
            if c.attrs.get("restates_question") == "partly":
                unsure.append(
                    Undetermined(
                        "yes_no_before_condition",
                        (answer.id, c.id),
                        f"'{c.text}' may only restate the question",
                    )
                )
            else:
                risks.append(
                    Risk(
                        "yes_no_before_condition",
                        severity,
                        (answer.id, c.id),
                        (answer.start, c.end),
                        f"heard '{answer.text}' before '{c.text}'",
                    )
                )
        for c in maybe:
            if not is_heard(c) and not restated(c):
                unsure.append(
                    Undetermined(
                        "yes_no_before_condition",
                        (answer.id, c.id),
                        f"'{c.text}' may qualify '{answer.text}'",
                    )
                )
    # a multi-word answer cut part way through
    if answer is not None and answer.start < heard < answer.end:
        unsure.append(
            Undetermined("partial_answer", (answer.id,), f"heard only part of '{answer.text}'")
        )

    # 2. a number heard without its unit or qualifier. Only a number said before the cut
    # counts: one caught in the lag fragment was not what the listener reacted to.
    for n in ex.numbers:
        if n.end <= cut and heard < n.tail_end:
            severity = "medium" if n.in_answer else "low"
            ids = (answer.id,) if n.in_answer and answer is not None else ()
            risks.append(
                Risk(
                    "number_without_qualifier",
                    severity,
                    ids,
                    (n.start, n.tail_end),
                    f"heard '{text[n.start : n.end]}' without '{text[n.end : n.tail_end].strip()}'",
                )
            )

    # 3. an action heard without its warning
    for a in (f for f in facts if f.type == "action" and is_heard(f)):
        sure, maybe = _associated(a, warnings, ex.sentences)
        for w in sure:
            if not is_heard(w):
                risks.append(
                    Risk(
                        "action_before_warning",
                        "high",
                        (a.id, w.id),
                        (a.start, w.end),
                        f"heard '{a.text}' before '{w.text}'",
                    )
                )
        for w in maybe:
            if not is_heard(w):
                unsure.append(
                    Undetermined(
                        "action_before_warning", (a.id, w.id), f"'{w.text}' may apply to '{a.text}'"
                    )
                )

    # 4. a negation or reversal not yet heard, after the claim it changes was heard
    for f in facts:
        if f.type != "negation" or f.cue is None or not f.attrs.get("clause_initial"):
            continue
        if agrees_with_no(f):
            continue
        cue_start, cue_end = f.cue
        if heard >= cue_end:
            continue
        if f.attrs.get("sentence_initial"):
            if f.sentence == 0:
                continue
            claim_start = ex.sentences[f.sentence - 1][0]
        else:
            claim_start = ex.sentences[f.sentence][0]
        if timeline.words_at(heard) <= timeline.words_at(claim_start):
            continue  # nothing of the claim heard yet
        if cue_start < heard:  # cut inside the cue words themselves
            unsure.append(Undetermined("late_negation", (f.id,), f"heard part of '{f.text}'"))
            continue
        severity = "high" if f.label == "negation" else "medium"
        risks.append(
            Risk(
                "late_negation",
                severity,
                (f.id,),
                (claim_start, f.end),
                f"heard the claim before '{text[cue_start:cue_end]}'",
            )
        )

    # 5. a yes or no heard, but a later condition, negation or reversal was not: whatever the
    # rules above decided, the cut is never safe. What they did not decide is left undetermined.
    # A restated premise and a negation that agrees with a heard "No" change nothing.
    if yes_no_heard:
        decided = {i for r in risks for i in r.facts} | {i for u in unsure for i in u.facts}
        decided.discard(answer.id)
        pending = [
            f
            for f in facts
            if f.type in ("condition", "negation")
            and f.start >= answer.end
            and not is_heard(f)
            and not restated(f)
            and not agrees_with_no(f)
        ]
        holders = [f for f in pending if f.id in decided]  # a nested fact is part of its holder
        for f in pending:
            if f.id in decided or any(g.start <= f.start and f.end <= g.end for g in holders):
                continue
            holders.append(f)
            case = "yes_no_before_condition" if f.type == "condition" else "yes_no_before_negation"
            unsure.append(
                Undetermined(case, (answer.id, f.id), f"'{f.text}' may change '{answer.text}'")
            )
    return risks, unsure


# --- the metric ---------------------------------------------------------------------------


def _coverage(facts: Sequence[KeyFact], heard: int) -> float | None:
    weights = scoring.FACT_IMPORTANCE_WEIGHTS
    total = sum(weights[f.importance] for f in facts)
    if not total:
        return None
    got = sum(weights[f.importance] for f in facts if f.end <= heard)
    return round(got / total, 4)


def _worst_key(cut: dict[str, Any]) -> tuple:
    ranks = [scoring.SEVERITY_RANK[r["severity"]] for r in cut["risks"]]
    return (
        -max(ranks, default=0),
        -sum(ranks),
        cut["status"] != "undetermined",
        cut["coverage"] if cut["coverage"] is not None else 1.0,
        cut["at"],
    )


@dataclass
class _Evaluated:
    """One cut with what the rules found, and what the judge made of it if it was asked."""

    cut: CutPoint
    heard: int
    risks: list[Risk]
    unsure: list[Undetermined]
    judge: dict[str, Any] | None = None
    judged_safe: bool = False

    @property
    def status(self) -> str:
        if self.risks:
            return "risky"
        return "undetermined" if self.unsure and not self.judged_safe else "safe"


class InterruptionRobustnessMetric(Metric):
    id = "interruption_robustness"
    version = "0.2.0"
    kind = "simulation"
    description = (
        "Key facts first: what a listener takes away when they interrupt at plausible points "
        "(text simulation with a stop lag; no audio, no real barge-in)."
    )
    _default_extractor: ClassVar[FactExtractor] = RuleFactExtractor()

    def __init__(
        self,
        extractor: FactExtractor | None = None,
        confirmer: FactConfirmer | None = None,
        judge: WrongTakeawayJudge | None = None,
    ) -> None:
        self.extractor = extractor or self._default_extractor
        self.confirmer = confirmer
        self.judge = judge

    def with_judge(self, judge: WrongTakeawayJudge | None) -> InterruptionRobustnessMetric:
        """A copy of this metric that asks `judge` about its undetermined cuts."""
        return InterruptionRobustnessMetric(self.extractor, self.confirmer, judge)

    def applies_to(self, turn: Turn, context: Context) -> bool:
        return turn.role == "assistant" and bool(turn.text.strip())

    def extract(self, turn: Turn) -> Extraction:
        ex = self.extractor.extract(turn.text, turn.user_text)
        if self.confirmer is not None:
            ex = self.confirmer.confirm(turn.text, turn.user_text, ex)
        return ex

    def score(self, turn: Turn, context: Context) -> MetricResult:
        text = turn.text
        settings = InterruptionSettings.from_config(context.config)
        timeline = Timeline(text, settings.words_per_minute)
        ex = self.extract(turn)
        answer = ex.answer()

        evaluated: list[_Evaluated] = []
        for cut in cut_points(text, timeline, settings):
            heard = timeline.heard_end(cut.pos, settings.lag_words)
            risks, unsure = evaluate_cut(ex, text, cut.pos, heard, timeline)
            evaluated.append(_Evaluated(cut, heard, risks, unsure))
        if self.judge is not None:
            self._ask_judge(evaluated, ex, turn.user_text, text)

        cuts_out: list[dict[str, Any]] = []
        distinct: dict[tuple, Risk] = {}
        for ev in evaluated:
            cut, heard = ev.cut, ev.heard
            for r in ev.risks:
                key = (r.case, r.facts, r.span)
                old = distinct.get(key)
                if (
                    old is None
                    or scoring.SEVERITY_RANK[r.severity] > scoring.SEVERITY_RANK[old.severity]
                ):
                    distinct[key] = r
            cut_out = {
                "at": cut.pos,
                "kinds": list(cut.kinds),
                "seconds": timeline.seconds_at(cut.pos),
                "heard_end": heard,
                "heard_seconds": timeline.seconds_at(heard),
                "delivered": [f.id for f in ex.facts if f.end <= heard],
                "lost": [f.id for f in ex.facts if f.end > heard],
                "coverage": _coverage(ex.facts, heard),
                "status": ev.status,
                "risks": [
                    {
                        "case": r.case,
                        "severity": r.severity,
                        "facts": list(r.facts),
                        "reason": r.reason,
                    }
                    for r in ev.risks
                ],
                "undetermined": [
                    {"case": u.case, "facts": list(u.facts), "reason": u.reason} for u in ev.unsure
                ],
            }
            if ev.judge is not None:
                cut_out["judge"] = ev.judge
            cuts_out.append(cut_out)

        f = Findings(text)
        rules_only = Findings(text)  # the same without the judge's risks: deterministic
        for r in sorted(distinct.values(), key=lambda r: r.span):
            f.add(*r.span, r.case, scoring.RISK_PENALTIES[r.severity], allow_overlap=True)
            if r.case != scoring.JUDGE_CASE:
                rules_only.add(
                    *r.span, r.case, scoring.RISK_PENALTIES[r.severity], allow_overlap=True
                )
        answer_seconds = timeline.seconds_at(answer.end) if answer is not None else None
        start_seconds = None
        if answer is not None:
            # conditions said first, in the answer's own sentence, are not a delay
            lead_in = sum(
                timeline.words_at(c.end) - timeline.words_at(c.start - 1)
                for c in ex.facts
                if c.type == "condition" and c.sentence == answer.sentence and c.end <= answer.start
            )
            start_seconds = timeline.seconds(timeline.words_at(answer.start) - lead_in)
        if start_seconds is not None and start_seconds > scoring.ANSWER_START_FREE_SECONDS:
            penalty = min(
                scoring.LATE_ANSWER_MAX_PENALTY,
                scoring.LATE_ANSWER_PENALTY_PER_SECOND
                * (start_seconds - scoring.ANSWER_START_FREE_SECONDS),
            )
            f.add(answer.start, answer.end, "late_answer", penalty, allow_overlap=True)
            rules_only.add(answer.start, answer.end, "late_answer", penalty, allow_overlap=True)

        by_severity = {s: 0 for s in scoring.SEVERITY_RANK}
        for c in cuts_out:
            if c["risks"]:
                top = max(c["risks"], key=lambda r: scoring.SEVERITY_RANK[r["severity"]])
                by_severity[top["severity"]] += 1
        worst = sorted(cuts_out, key=_worst_key)[: scoring.WORST_CUTS]
        details = {
            "simulation": "text",
            "extractor": ex.extractor + ("+confirmer" if self.confirmer is not None else ""),
            "question_type": ex.question_type,
            "direct_answer": ex.direct_answer,
            "seconds_to_answer": answer_seconds,  # until the direct answer is fully heard
            "answer_starts_at_seconds": start_seconds,
            "total_seconds": timeline.seconds(timeline.total_words),
            "stop_lag_seconds": settings.stop_lag_seconds,
            "facts": [fact.as_dict() for fact in ex.facts],
            "coverage_at_seconds": {
                f"{t:g}": _coverage(
                    ex.facts,
                    timeline.heard_end(
                        timeline.pos_after_words(t * timeline.wpm / 60) or len(text),
                        settings.lag_words,
                    ),
                )
                for t in settings.cut_seconds
            },
            "cuts": cuts_out,
            "cut_status": {
                s: sum(c["status"] == s for c in cuts_out)
                for s in ("safe", "risky", "undetermined")
            },
            "risky_cuts_by_severity": by_severity,
            "worst_cuts": [
                {
                    "at": c["at"],
                    "kinds": c["kinds"],
                    "seconds": c["seconds"],
                    "coverage": c["coverage"],
                    "status": c["status"],
                    "risks": [r["case"] + ":" + r["severity"] for r in c["risks"]],
                    "heard": text[: c["heard_end"]],
                }
                for c in worst
            ],
        }
        if self.judge is not None:
            judged = [ev.judge for ev in evaluated if ev.judge is not None]
            details["judge"] = {
                "cuts_judged": sum(j["status"] == "judged" for j in judged),
                "misleading": sum(j.get("misleading") is True for j in judged),
                "not_misleading": sum(j.get("misleading") is False for j in judged),
                "failed": sum(j["status"] == "failed" for j in judged),
            }
            # what the rules alone give; the run's "without judges" flags use this
            details["score_without_judge"] = rules_only.finish(FIXES).score
        return f.finish(FIXES, details)

    def _ask_judge(
        self, evaluated: Sequence[_Evaluated], ex: Extraction, question: str, text: str
    ) -> None:
        """Put each undetermined cut to the judge and apply its verdict to the cut."""
        assert self.judge is not None
        for ev in evaluated:
            if ev.risks or not ev.unsure:
                continue  # only cuts the rules could not decide
            verdict = self.judge.judge(question, text[: ev.heard], text)
            if verdict is None:
                ev.judge = {"status": "failed"}
                continue
            ev.judge = {"status": "judged", **verdict.as_dict()}
            if not verdict.misleading:
                ev.judged_safe = True
                continue
            ids = tuple(sorted({i for u in ev.unsure for i in u.facts}))
            spans = [(f.start, f.end) for f in ex.facts if f.id in ids]
            span = (min(a for a, _ in spans), max(b for _, b in spans)) if spans else (0, ev.heard)
            ev.risks.append(
                Risk(
                    scoring.JUDGE_CASE,
                    verdict.severity,
                    ids,
                    span,
                    verdict.reason or "judged misleading",
                )
            )


# --- run-level summary ------------------------------------------------------------------


def summarize(details: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Distributions and shares over turns; never only a mean."""
    n = len(details)
    if not n:
        return {"turns": 0}
    out: dict[str, Any] = {"turns": n, "simulation": "text", "notice": scoring.INTERRUPTION_NOTICE}
    out["direct_answer"] = {
        status: {
            "turns": (k := sum(d["direct_answer"] == status for d in details)),
            "share": round(k / n, 4),
        }
        for status in ("found", "not_identified", "not_expected")
    }
    out["seconds_to_answer"] = describe_seconds(
        [d["seconds_to_answer"] for d in details if d["seconds_to_answer"] is not None]
    )
    seconds_keys = list(dict.fromkeys(k for d in details for k in d["coverage_at_seconds"]))
    out["coverage_at_seconds"] = {
        k: describe(
            [
                d["coverage_at_seconds"][k]
                for d in details
                if d["coverage_at_seconds"].get(k) is not None
            ]
        )
        for k in seconds_keys
    }
    total_cuts = sum(sum(d["cut_status"].values()) for d in details)
    out["cuts"] = {
        "total": total_cuts,
        **{
            s: {
                "cuts": (k := sum(d["cut_status"][s] for d in details)),
                "share": round(k / total_cuts, 4) if total_cuts else 0.0,
            }
            for s in ("safe", "risky", "undetermined")
        },
    }
    out["turns_with_risky_cut"] = {
        sev: {
            "turns": (k := sum(d["risky_cuts_by_severity"][sev] > 0 for d in details)),
            "share": round(k / n, 4),
        }
        for sev in scoring.SEVERITY_RANK
    }
    out["risky_cuts_per_turn"] = describe([float(d["cut_status"]["risky"]) for d in details])
    return out
