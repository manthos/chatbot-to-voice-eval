"""Compare two logs of the same conversations: what did a change to the agent do to speakability?

`compare_messages` scores both logs with one config (and, with a client factory, the same
judge settings), pairs their turns, and reports on the pairs only:

- Pairing is by conversation id and turn position. Two turns are paired only when their user
  text is the same (whitespace aside); a turn without a partner, or whose user text differs,
  is listed and left out, never paired.
- Per metric: flagged share before and after, the difference, and how many paired turns were
  fixed, newly flagged or unchanged. A metric counts for a pair only when both sides scored it.
  Rule and simulation metrics are read at their rules-only score (what the run reports as
  "without judges"); judge metrics at their own score, and only with `--judge`.
- A turn is flagged, for a pair, when any metric scored on both sides is below its threshold.
- The correctness guard (`guard.py`, and with `--judge` `guard_judge.py`) reads each pair's
  text for facts that disappeared, appeared or changed. It is reported next to the voice
  result and never changes a score or a flagged share. Its one effect is that a turn it
  suspects of a fact change is not counted as fixed. The figures "without judges" use the
  rules of the guard only; the model's findings (`--judge`) count only in the "with judges"
  figures.

One run on each side cannot show that the change caused the difference, and replaying the same
user messages against a changed agent only approximates a multi-turn conversation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from . import __version__
from . import guard as guard_rules
from .addendum import split_lines, voice_prompt_lines
from .aggregate import describe_seconds
from .config import ConfigError, RunConfig
from .guard_judge import NOTICE as GUARD_MODEL_NOTICE
from .guard_judge import FactCheckJudge, check_pair
from .llm import LLMClient
from .metrics.registry import MetricRegistry
from .runner import EXCERPT_CHARS, run_messages
from .schema import Message
from .scoring import DISCLAIMER

COMPARE_NOTICE = (
    "One run on each side shows no causal effect: a difference can come from your change, from "
    "the model's own variation or from the replayed conversation taking another course. "
    "Replaying the same user messages is only an approximation of multi-turn behaviour, since "
    "later user messages were written for the earlier answers."
)
SMALL_SAMPLE = 10  # fewer paired turns than this: say that shares move in big steps
SECONDS_STATS = ("mean", "median", "p75", "p90", "max", "total")
GUARD_LIST_LIMIT = 10  # suspected or undetermined turns printed on the console


class PairingError(ValueError):
    """The two logs have no turn in common."""


def _excerpt(text: str, limit: int = EXCERPT_CHARS) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _same_user_text(a: str, b: str) -> bool:
    return " ".join(a.split()) == " ".join(b.split())


# --- pairing -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Pairing:
    pairs: list[tuple[dict[str, Any], dict[str, Any]]]
    unmatched_before: list[dict[str, Any]]
    unmatched_after: list[dict[str, Any]]
    mismatched: list[dict[str, Any]]

    def as_dict(self, before_turns: int, after_turns: int) -> dict[str, Any]:
        return {
            "before_turns": before_turns,
            "after_turns": after_turns,
            "paired": len(self.pairs),
            "unmatched_before": self.unmatched_before,
            "unmatched_after": self.unmatched_after,
            "mismatched_user_text": self.mismatched,
        }


def _by_conversation(turns: Sequence[dict[str, Any]]) -> dict[str, dict[int, dict[str, Any]]]:
    out: dict[str, dict[int, dict[str, Any]]] = {}
    for t in turns:
        out.setdefault(t["conversation_id"], {})[t["turn_id"]] = t
    return out


def _entry(turn: dict[str, Any], reason: str) -> dict[str, Any]:
    return {
        "conversation_id": turn["conversation_id"],
        "turn_id": turn["turn_id"],
        "reason": reason,
        "user_text": _excerpt(turn["user_text"]),
    }


def pair_turns(before: Sequence[dict[str, Any]], after: Sequence[dict[str, Any]]) -> Pairing:
    """Pair report turns by conversation id and position; check that the user text matches."""
    b_conv, a_conv = _by_conversation(before), _by_conversation(after)
    order = [*b_conv, *(c for c in a_conv if c not in b_conv)]
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    only_b: list[dict[str, Any]] = []
    only_a: list[dict[str, Any]] = []
    mismatched: list[dict[str, Any]] = []
    for cid in order:
        bt, at = b_conv.get(cid, {}), a_conv.get(cid, {})
        for tid in sorted({*bt, *at}):
            tb, ta = bt.get(tid), at.get(tid)
            if tb is not None and ta is not None:
                if _same_user_text(tb["user_text"], ta["user_text"]):
                    pairs.append((tb, ta))
                else:
                    mismatched.append(
                        {
                            "conversation_id": cid,
                            "turn_id": tid,
                            "before_user_text": _excerpt(tb["user_text"]),
                            "after_user_text": _excerpt(ta["user_text"]),
                        }
                    )
            elif tb is not None:
                reason = (
                    "conversation is not in after"
                    if cid not in a_conv
                    else "after has no turn at this position"
                )
                only_b.append(_entry(tb, reason))
            elif ta is not None:
                reason = (
                    "conversation is not in before"
                    if cid not in b_conv
                    else "before has no turn at this position"
                )
                only_a.append(_entry(ta, reason))
    return Pairing(pairs, only_b, only_a, mismatched)


# --- the voice comparison ------------------------------------------------------------------


def _flagged(result: dict[str, Any], kind: str, threshold: float, rules_only: bool) -> bool:
    score = result["score"]
    if rules_only and kind != "judge":
        score = result["details"].get("score_without_judge", score)
    return score < threshold


def _blocks_fix(g: dict[str, Any], with_model: bool) -> bool:
    """Does the guard suspect a fact change? The figures without judges read the rules only;
    those with judges also take the model's findings."""
    return (g["status"] if with_model else g["rules_status"]) == guard_rules.SUSPECTED


def _bucket(before: bool, after: bool, fact_change: bool) -> str:
    if before and not after:
        return "fixed_with_fact_change" if fact_change else "fixed"
    if after and not before:
        return "newly_flagged"
    return "unchanged_flagged" if before else "unchanged_clean"


def _counts(rows: Sequence[tuple[bool, bool, bool]]) -> dict[str, Any]:
    """Summary of (flagged before, flagged after, suspected fact change) per paired turn."""
    n = len(rows)
    tally = {"fixed": 0, "fixed_with_fact_change": 0, "newly_flagged": 0}
    unchanged_flagged = unchanged_clean = 0
    for b, a, g in rows:
        kind = _bucket(b, a, g)
        if kind == "unchanged_flagged":
            unchanged_flagged += 1
        elif kind == "unchanged_clean":
            unchanged_clean += 1
        else:
            tally[kind] += 1
    fb = sum(b for b, _, _ in rows)
    fa = sum(a for _, a, _ in rows)
    share_b = round(fb / n, 4) if n else None
    share_a = round(fa / n, 4) if n else None
    return {
        "paired_turns": n,
        "flagged_before": fb,
        "flagged_after": fa,
        "share_before": share_b,
        "share_after": share_a,
        "delta": round(share_a - share_b, 4) if n else None,
        **tally,
        "unchanged": unchanged_flagged + unchanged_clean,
        "unchanged_flagged": unchanged_flagged,
    }


def _seconds(turn: dict[str, Any]) -> float | None:
    m = turn["metrics"].get("spoken_duration")
    return m["details"]["seconds"] if m else None


def _seconds_block(pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    both = [
        (s_b, s_a) for tb, ta in pairs if None not in (s_b := _seconds(tb), s_a := _seconds(ta))
    ]
    before = describe_seconds([b for b, _ in both])
    after = describe_seconds([a for _, a in both])
    delta = (
        {k: round(after[k] - before[k], 2) for k in SECONDS_STATS if k in before and k in after}
        if both
        else {}
    )
    shorter = sum(a < b for b, a in both)
    longer = sum(a > b for b, a in both)
    return {
        "paired_turns": len(both),
        "before": before,
        "after": after,
        "delta": delta,
        "turns_shorter": shorter,
        "turns_longer": longer,
        "turns_same": len(both) - shorter - longer,
    }


# --- the guard -----------------------------------------------------------------------------


def _guard_summary(
    pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    guards: Sequence[dict[str, Any]],
    model: FactCheckJudge | None,
) -> dict[str, Any]:
    statuses = (guard_rules.IDENTICAL, guard_rules.OK, "undetermined", "suspected")
    status = dict.fromkeys(statuses, 0)
    rules_status = dict.fromkeys(statuses, 0)
    link_changes: list[dict[str, Any]] = []
    by_kind: dict[str, dict[str, int]] = {
        k: {"suspected": 0, "undetermined": 0} for k in guard_rules.KINDS
    }
    by_rules = by_model = both = unchecked = 0
    turns: list[dict[str, Any]] = []
    for (tb, ta), g in zip(pairs, guards, strict=True):
        status[g["status"]] += 1
        rules_status[g["rules_status"]] += 1
        if g["links"]["removed"] or g["links"]["added"]:
            link_changes.append(
                {"conversation_id": ta["conversation_id"], "turn_id": ta["turn_id"], **g["links"]}
            )
        for f in g["rules"]["findings"]:
            by_kind[f["kind"]][f["status"]] += 1
        rules_s = g["rules"]["status"] == guard_rules.SUSPECTED
        model_s = bool(g["model"]) and g["model"]["status"] == "suspected"
        by_rules += rules_s and not model_s
        by_model += model_s and not rules_s
        both += rules_s and model_s
        unchecked += bool(g["model"]) and g["model"]["status"] == "unchecked"
        if g["status"] in ("suspected", "undetermined"):
            turns.append(
                {
                    "conversation_id": ta["conversation_id"],
                    "turn_id": ta["turn_id"],
                    "status": g["status"],
                    "rules_status": g["rules_status"],
                    "findings": g["rules"]["findings"],
                    "model": g["model"],
                    "before_excerpt": _excerpt(tb["text"]),
                    "after_excerpt": _excerpt(ta["text"]),
                }
            )
    turns.sort(key=lambda t: t["status"] != "suspected")  # suspected first, then log order
    return {
        "notice": guard_rules.NOTICE,
        "model_notice": GUARD_MODEL_NOTICE if model is not None else None,
        "model_checked": model is not None,
        "pairs": len(pairs),
        **{f"{k}_pairs": v for k, v in status.items()},
        "rules_only_pairs": rules_status,
        "link_changes": link_changes,
        "suspected_by": {"rules": by_rules, "model": by_model, "both": both},
        "model_unchecked": unchecked,
        "findings_by_kind": by_kind,
        "turns": turns,
    }


# --- the report ----------------------------------------------------------------------------


def _run_summary(report: dict[str, Any]) -> dict[str, Any]:
    s = report["summary"]
    return {
        "input": report["input"],
        "turns": s["turns"],
        "scored_turns": s["scored_turns"],
        "flagged_turns": s["flagged_turns"],
        "flagged_share": s["flagged_share"],
        "with_judges": s["with_judges"],
        "spoken_seconds": s["spoken_seconds"],
        "passed": s["passed"],
    }


def _metric_rows(
    pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    guards: Sequence[dict[str, Any]],
    metrics: Sequence[dict[str, str]],
    config: RunConfig,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in metrics:
        mid, kind = m["id"], m["kind"]
        th = config.threshold(mid)
        rows: list[tuple[bool, bool, bool]] = []
        scores_b: list[float] = []
        scores_a: list[float] = []
        for (tb, ta), g in zip(pairs, guards, strict=True):
            rb, ra = tb["metrics"].get(mid), ta["metrics"].get(mid)
            if rb is None or ra is None:
                continue
            rows.append(
                (
                    _flagged(rb, kind, th, True),
                    _flagged(ra, kind, th, True),
                    _blocks_fix(g, with_model=kind == "judge"),
                )
            )
            for result, bucket in ((rb, scores_b), (ra, scores_a)):
                bucket.append(
                    result["score"]
                    if kind == "judge"
                    else result["details"].get("score_without_judge", result["score"])
                )
        row = _counts(rows)
        row.update(kind=kind, threshold=th)
        row["median_score_before"] = _median(scores_b)
        row["median_score_after"] = _median(scores_a)
        out[mid] = row
    return out


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    mid = len(xs) // 2
    return round(xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2, 4)


def _overall(
    pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    guards: Sequence[dict[str, Any]],
    metrics: Sequence[dict[str, str]],
    config: RunConfig,
    rules_only: bool,
) -> tuple[dict[str, Any], list[int]]:
    """Turn-level flagged counts over the pairs that have a metric scored on both sides, and
    the indices of the pairs newly flagged."""
    kinds = {m["id"]: m["kind"] for m in metrics}
    rows: list[tuple[bool, bool, bool]] = []
    newly: list[int] = []
    not_comparable = 0
    for i, ((tb, ta), g) in enumerate(zip(pairs, guards, strict=True)):
        common = [
            mid
            for mid in kinds
            if mid in tb["metrics"]
            and mid in ta["metrics"]
            and not (rules_only and kinds[mid] == "judge")
        ]
        if not common:
            not_comparable += 1
            continue
        fb = any(
            _flagged(tb["metrics"][m], kinds[m], config.threshold(m), rules_only) for m in common
        )
        fa = any(
            _flagged(ta["metrics"][m], kinds[m], config.threshold(m), rules_only) for m in common
        )
        rows.append((fb, fa, _blocks_fix(g, with_model=not rules_only)))
        if fa and not fb:
            newly.append(i)
    out = _counts(rows)
    out["not_comparable"] = not_comparable
    return out, newly


def _turn_entry(
    tb: dict[str, Any],
    ta: dict[str, Any],
    g: dict[str, Any],
    metrics: Sequence[dict[str, str]],
    config: RunConfig,
    rules_only: bool,
) -> dict[str, Any]:
    """What changed in one pair: the metrics that went from clean to flagged (or back)."""
    kinds = {m["id"]: m["kind"] for m in metrics}
    changed: list[dict[str, Any]] = []
    for mid, kind in kinds.items():
        rb, ra = tb["metrics"].get(mid), ta["metrics"].get(mid)
        if rb is None or ra is None or (rules_only and kind == "judge"):
            continue
        th = config.threshold(mid)
        fb, fa = _flagged(rb, kind, th, rules_only), _flagged(ra, kind, th, rules_only)
        if fb != fa:
            changed.append(
                {
                    "metric": mid,
                    "score_before": rb["details"].get("score_without_judge", rb["score"])
                    if rules_only and kind != "judge"
                    else rb["score"],
                    "score_after": ra["details"].get("score_without_judge", ra["score"])
                    if rules_only and kind != "judge"
                    else ra["score"],
                    "became": "flagged" if fa else "clean",
                    "flags_after": ra["flags"],
                }
            )
    return {
        "conversation_id": ta["conversation_id"],
        "turn_id": ta["turn_id"],
        "user_text": _excerpt(ta["user_text"]),
        "metrics": changed,
        "before_excerpt": _excerpt(tb["text"]),
        "after_excerpt": _excerpt(ta["text"]),
        "guard": g["rules_status"],
        **({} if rules_only else {"guard_with_judges": g["status"]}),
    }


def _still_flagged(
    ta: dict[str, Any], metrics: Sequence[dict[str, str]], config: RunConfig, rules_only: bool
) -> bool:
    """Whether the after turn is flagged overall, by any metric scored on it in this view."""
    for m in metrics:
        result = ta["metrics"].get(m["id"])
        if result is None or (rules_only and m["kind"] == "judge"):
            continue
        if _flagged(result, m["kind"], config.threshold(m["id"]), rules_only):
            return True
    return False


def compare_messages(
    before: Sequence[Message],
    after: Sequence[Message],
    config: RunConfig,
    registry: MetricRegistry | None = None,
    sources: tuple[str, str] = ("before", "after"),
    client_factory: Callable[[], LLMClient] | None = None,
) -> dict[str, Any]:
    """Score both logs with `config`, pair their turns and compare. With `client_factory`
    (a function returning a new client with the same settings) the judges run: one client per
    log, so each side gets the same call cap, and a third for the guard's fact check."""
    clients = [client_factory() for _ in range(3)] if client_factory else [None, None, None]
    judging = client_factory is not None
    reports = []
    for side, messages, client, source in (
        ("before", before, clients[0], sources[0]),
        ("after", after, clients[1], sources[1]),
    ):
        try:
            reports.append(run_messages(messages, config, registry, source=source, client=client))
        except ConfigError as exc:
            raise ConfigError(f"{side} log ({source}): {exc}") from exc
    rep_b, rep_a = reports
    fact_judge = FactCheckJudge(clients[2]) if clients[2] is not None else None

    pairing = pair_turns(rep_b["turns"], rep_a["turns"])
    if not pairing.pairs:
        raise PairingError(
            "no turn could be paired: the logs share no conversation id and turn position with "
            "the same user text"
        )
    pairs = pairing.pairs
    guards = [check_pair(ta["user_text"], tb["text"], ta["text"], fact_judge) for tb, ta in pairs]
    metrics = rep_b["metrics"]

    overall, newly = _overall(pairs, guards, metrics, config, rules_only=True)
    newly_turns = [_turn_entry(*pairs[i], guards[i], metrics, config, True) for i in newly]
    with_judges = None
    if judging:
        with_judges, newly_j = _overall(pairs, guards, metrics, config, rules_only=False)
        extra = [i for i in newly_j if i not in newly]
        for i in extra:
            entry = _turn_entry(*pairs[i], guards[i], metrics, config, False)
            entry["only_with_judges"] = True
            newly_turns.append(entry)
    fixed_turns, blocked_turns = [], []
    for (tb, ta), g in zip(pairs, guards, strict=True):
        entry = _turn_entry(tb, ta, g, metrics, config, True)
        went_clean = [m for m in entry["metrics"] if m["became"] == "clean"]
        if not went_clean:
            continue
        entry["still_flagged"] = _still_flagged(ta, metrics, config, True)
        (blocked_turns if _blocks_fix(g, with_model=False) else fixed_turns).append(entry)
    blocked_with_judges = None
    if judging:  # fixed in the with-judges view, but a rule or the model suspects a fact change
        blocked_with_judges = []
        for (tb, ta), g in zip(pairs, guards, strict=True):
            entry = _turn_entry(tb, ta, g, metrics, config, False)
            if _blocks_fix(g, with_model=True) and any(
                m["became"] == "clean" for m in entry["metrics"]
            ):
                entry["still_flagged"] = _still_flagged(ta, metrics, config, False)
                blocked_with_judges.append(entry)

    per_metric = _metric_rows(pairs, guards, metrics, config)
    warnings = _warnings(rep_b, rep_a, pairing, overall, per_metric, pairs, judging)
    lines = voice_prompt_lines(
        [ln for m in t["metrics"].values() for ln in split_lines(m["suggested_fix"])]
        for t in rep_a["turns"]
    )
    return {
        "tool": "speakeval",
        "version": __version__,
        "notice": DISCLAIMER,
        "compare_notice": COMPARE_NOTICE,
        "inputs": {"before": sources[0], "after": sources[1]},
        "config": config.as_dict(),
        "judging": judging,
        "pairing": pairing.as_dict(len(rep_b["turns"]), len(rep_a["turns"])),
        "runs": {"before": _run_summary(rep_b), "after": _run_summary(rep_a)},
        "flagged_turns": overall,
        "flagged_turns_with_judges": with_judges,
        "per_metric": per_metric,
        "spoken_seconds": _seconds_block(pairs),
        "newly_flagged_turns": newly_turns,
        "fixed_turns": fixed_turns,
        "fixed_with_fact_change_turns": blocked_turns,
        "fixed_with_fact_change_turns_with_judges": blocked_with_judges,
        "correctness_guard": _guard_summary(pairs, guards, fact_judge),
        "warnings": warnings,
        "judge": (
            {
                "before": rep_b["judge"],
                "after": rep_a["judge"],
                "correctness_guard": fact_judge.report() if fact_judge else None,
            }
            if judging
            else None
        ),
        "suggested_voice_prompt": lines,
        "suggested_voice_prompt_source": "after",
    }


def _warnings(
    rep_b: dict[str, Any],
    rep_a: dict[str, Any],
    pairing: Pairing,
    overall: dict[str, Any],
    per_metric: dict[str, Any],
    pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    judging: bool,
) -> list[str]:
    out: list[str] = []
    left = len(pairing.unmatched_before) + len(pairing.unmatched_after) + len(pairing.mismatched)
    if left:
        out.append(
            f"{left} turn(s) could not be paired (unmatched "
            f"{len(pairing.unmatched_before)} before, {len(pairing.unmatched_after)} after; "
            f"user text differs {len(pairing.mismatched)}) and are left out of every figure below."
        )
    if overall["not_comparable"]:
        out.append(
            f"{overall['not_comparable']} paired turn(s) have no metric scored on both sides "
            "(for example an empty answer); they are checked by the guard only."
        )
    if overall["paired_turns"] and overall["paired_turns"] < SMALL_SAMPLE:
        step = 100 / overall["paired_turns"]
        out.append(
            f"only {overall['paired_turns']} paired turns: one turn moves a flagged share by "
            f"{step:.0f} points."
        )
    if judging:
        for mid, row in per_metric.items():
            if row["kind"] != "judge":
                continue
            both = row["paired_turns"]
            withtext = sum(1 for tb, ta in pairs if tb["text"].strip() and ta["text"].strip())
            if both < withtext:
                out.append(
                    f"{mid}: scored on both sides for {both} of {withtext} paired turns; the "
                    "rest are left out of its row (see the judge warnings of each run)."
                )
    for side, rep in (("before", rep_b), ("after", rep_a)):
        for w in (rep["judge"] or {}).get("warnings", []):
            out.append(f"{side}: {w}")
    return out


# --- console -------------------------------------------------------------------------------


def _share(n: int, total: int, share: float | None) -> str:
    return f"{n}/{total} ({share:.0%})" if share is not None else "-"


def format_comparison(report: dict[str, Any], newly_limit: int = 5) -> str:
    p = report["pairing"]
    out = [
        f"speakeval compare: {report['inputs']['before']} -> {report['inputs']['after']}",
        report["notice"],
        report["compare_notice"],
        "",
        f"Turns: before {p['before_turns']}, after {p['after_turns']}, paired {p['paired']}; "
        f"unmatched {len(p['unmatched_before'])} before / {len(p['unmatched_after'])} after, "
        f"user text differs {len(p['mismatched_user_text'])}",
    ]
    for label, rows in (
        ("only in before", p["unmatched_before"]),
        ("only in after", p["unmatched_after"]),
    ):
        out += [f"  {label}: {r['conversation_id']}#{r['turn_id']}  {r['reason']}" for r in rows]
    for r in p["mismatched_user_text"]:
        out.append(
            f"  user text differs: {r['conversation_id']}#{r['turn_id']}  "
            f"before {r['before_user_text']!r}  after {r['after_user_text']!r}"
        )
    out += _flagged_lines(report)
    out += _metric_lines(report)
    out += _seconds_lines(report["spoken_seconds"])
    out += _newly_lines(report, newly_limit)
    out += _guard_lines(report)
    if report["judge"]:
        out += _judge_lines(report["judge"])
    for w in report["warnings"]:
        out.append(f"WARNING: {w}")
    if report["suggested_voice_prompt"]:
        out += ["", "Voice-prompt lines still suggested for the after log (most frequent first)"]
        out += [f"  - {x['line']}" for x in report["suggested_voice_prompt"][:5]]
    return "\n".join(out)


AFTER_PARTS_NOTE = (
    "  After a change, a turn flagged before is either still flagged, or no longer flagged. "
    "The guard rules suspect a changed fact in some of the latter: they are not a clean "
    "improvement and are counted apart."
)


def _flagged_lines(report: dict[str, Any]) -> list[str]:
    out = ["", "Flagged turns (paired turns with a metric scored on both sides)"]
    views = [("without judges", report["flagged_turns"])]
    if report["flagged_turns_with_judges"]:
        views.append(("with judges", report["flagged_turns_with_judges"]))
    for label, f in views:
        n = f["paired_turns"]
        suspect, clean = f["fixed_with_fact_change"], f["fixed"]
        still = f"{_share(f['flagged_after'], n, f['share_after'])}"
        if f["newly_flagged"]:
            still += f", {f['newly_flagged']} of them newly flagged"
        out += [
            f"  {label}",
            f"    before: flagged {_share(f['flagged_before'], n, f['share_before'])}",
            f"    after:  still flagged {still}",
            f"            no longer flagged, fact change suspected "
            f"{_share(suspect, n, suspect / n if n else None)}",
            f"            no longer flagged, none suspected "
            f"{_share(clean, n, clean / n if n else None)}",
        ]
    out.append(AFTER_PARTS_NOTE)
    return out


def _metric_lines(report: dict[str, Any]) -> list[str]:
    rows = report["per_metric"]
    w = max([22, *(len(m) + 2 for m in rows)])
    out = [
        "",
        "Per metric: flagged before, and the same turns after (counts of paired turns)",
        f"{'metric':<{w}}{'paired':>7}{'before':>8}{'still':>7}{'suspect':>9}{'clean':>7}{'new':>5}",
    ]
    for mid, r in rows.items():
        if not r["paired_turns"]:
            out.append(f"{mid:<{w}}  (not scored on both sides for any pair)")
            continue
        out.append(
            f"{mid:<{w}}{r['paired_turns']:>7}{r['flagged_before']:>8}"
            f"{r['flagged_after']:>7}{r['fixed_with_fact_change']:>9}{r['fixed']:>7}"
            f"{r['newly_flagged']:>5}"
        )
    out.append(
        "  still: flagged after (new ones included); suspect: no longer flagged but the guard "
        "suspects a changed fact; clean: no longer flagged, none suspected; new: newly flagged"
    )
    return out


def _seconds_lines(s: dict[str, Any]) -> list[str]:
    if not s["paired_turns"]:
        return []
    b, a, d = s["before"], s["after"], s["delta"]
    out = ["", f"Spoken seconds (estimate, {s['paired_turns']} paired turns)"]
    for label, key in (
        ("median", "median"),
        ("p75", "p75"),
        ("p90", "p90"),
        ("max", "max"),
        ("total", "total"),
    ):
        out.append(f"  {label:<7}{b[key]:>8.1f} -> {a[key]:>8.1f}  ({d[key]:+.1f})")
    out.append(
        f"  shorter in {s['turns_shorter']} turn(s), longer in {s['turns_longer']}, "
        f"same in {s['turns_same']}"
    )
    return out


def _newly_lines(report: dict[str, Any], limit: int) -> list[str]:
    turns = report["newly_flagged_turns"]
    if not turns:
        return ["", "Newly flagged turns: none"]
    out = ["", f"Newly flagged turns ({len(turns)})"]
    for t in turns[:limit]:
        names = ", ".join(
            f"{m['metric']} {m['score_before']:.2f} -> {m['score_after']:.2f}"
            for m in t["metrics"]
            if m["became"] == "flagged"
        )
        tag = "  (judges only)" if t.get("only_with_judges") else ""
        out.append(f"  {t['conversation_id']}#{t['turn_id']}  {names}{tag}")
        out.append(f"    after: {t['after_excerpt']}")
    if len(turns) > limit:
        out.append(f"  ... {len(turns) - limit} more in the JSON report")
    return out


def _guard_lines(report: dict[str, Any]) -> list[str]:
    g = report["correctness_guard"]
    out = [
        "",
        "Correctness guard (separate from the voice result above)",
        "  " + g["notice"],
    ]
    if g["model_notice"]:
        out.append("  " + g["model_notice"])
    out.append(
        f"  {g['pairs']} pairs, rules only: suspected fact change "
        f"{g['rules_only_pairs']['suspected']}, undetermined "
        f"{g['rules_only_pairs']['undetermined']}, no difference found "
        f"{g['rules_only_pairs']['ok']}, identical {g['rules_only_pairs']['identical']}"
    )
    if g["model_checked"]:
        by = g["suspected_by"]
        out.append(
            f"  with the model: suspected {g['suspected_pairs']} (by rules only {by['rules']}, "
            f"by the model only {by['model']}, by both {by['both']})"
            + (f"; model could not check {g['model_unchecked']}" if g["model_unchecked"] else "")
        )
        out.append("  The figures above without judges use the rules only.")
    links = g["link_changes"]
    if links:
        removed = sum(bool(x["removed"]) for x in links)
        added = sum(bool(x["added"]) for x in links)
        out.append(
            f"  links removed in {removed} pair(s), added in {added} (reported apart: not a "
            "fact change; see link_changes in the JSON report)"
        )
    for t in g["turns"][:GUARD_LIST_LIMIT]:
        out.append(f"  {t['status'].upper():<13}{t['conversation_id']}#{t['turn_id']}")
        for f in t["findings"]:
            what = guard_rules.Finding(**f).describe()
            out.append(f"    {f['status']}: {what}")
        m = t["model"]
        if m and m["status"] == "suspected":
            for f in m["findings"]:
                quote = f["before_quote"] or f["after_quote"]
                out.append(f'    model: {f["change"]} {f["fact"]} ("{quote}")')
    if len(g["turns"]) > GUARD_LIST_LIMIT:
        out.append(f"  ... {len(g['turns']) - GUARD_LIST_LIMIT} more in the JSON report")
    return out


def calls_line(label: str, r: dict[str, Any]) -> list[str]:
    reasons = r["failure_reasons"]
    out = [
        f"  {label}: model {r['model']}  calls {r['calls']}  cache hits {r['cache_hits']}  "
        f"failures {r['failures']}" + (f" ({_reasons(reasons)})" if reasons else "")
    ]
    if "timeout" in reasons and r.get("timeout_seconds"):
        out.append(
            f"    {reasons['timeout']} call(s) timed out after {r['timeout_seconds']:g} s: "
            "raise llm.timeout_seconds in the config, or use a smaller model"
        )
    return out


def _judge_lines(j: dict[str, Any]) -> list[str]:
    out = ["", "Judges (each log and the fact check use their own client and call cap)"]
    for side in ("before", "after"):
        if j[side]:
            out += calls_line(side, j[side])
    c = j["correctness_guard"]
    if c:
        out += calls_line("fact check", c)
        discarded = c["findings_discarded"]
        out.append(
            f"    pairs checked {c['pairs_checked']}; findings kept {c['findings_kept']}, "
            f"thrown away {sum(discarded.values())}"
            + (f" ({_reasons(discarded)})" if discarded else "")
            + f"; claims left without a finding {c['unsupported_claim_pairs']}"
        )
    return out


def _reasons(counts: dict[str, int]) -> str:
    return ", ".join(f"{k} {v}" for k, v in counts.items())
