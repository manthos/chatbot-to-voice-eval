"""Score a log with the rule and simulation metrics and assemble the report."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from . import __version__
from .aggregate import describe, describe_seconds
from .config import ConfigError, RunConfig
from .metrics.base import Metric
from .metrics.builtin._wrong_takeaway import WrongTakeawayJudge
from .metrics.builtin.interruption_robustness import (
    InterruptionRobustnessMetric,
)
from .metrics.builtin.interruption_robustness import summarize as summarize_interruption
from .metrics.registry import MetricRegistry, default_registry
from .schema import Message
from .scoring import DISCLAIMER
from .turns import build_turns

INTERRUPTION = "interruption_robustness"

EXCERPT_CHARS = 120
RUNNABLE_KINDS = ("rule", "simulation")  # deterministic and offline; judges need a model


def select_metrics(
    config: RunConfig, registry: MetricRegistry, judge: WrongTakeawayJudge | None = None
) -> list[Metric]:
    if config.enabled is None:
        ids = [i for i in registry.ids() if registry.get(i).kind in RUNNABLE_KINDS]
    else:
        ids = list(config.enabled)
    metrics: list[Metric] = []
    for mid in ids:
        if mid not in registry:
            raise ConfigError(f"unknown metric {mid!r} (known metrics: {_runnable_ids(registry)})")
        metric = registry.get(mid)
        if metric.kind not in RUNNABLE_KINDS:
            raise ConfigError(
                f"metric {mid!r} is a {metric.kind} metric; only rule and simulation metrics run"
            )
        metrics.append(metric)
    if not metrics:
        raise ConfigError("no metrics to run")
    for section, table in (("weights", config.weights), ("thresholds", config.thresholds)):
        for mid in table:
            if mid not in ids:
                raise ConfigError(f"{section}.{mid}: metric is not enabled or unknown")
    if not any(config.weight(m.id) > 0 for m in metrics):
        raise ConfigError("at least one enabled metric needs a weight above 0")
    if judge is not None:
        if not any(m.id == INTERRUPTION for m in metrics):
            raise ConfigError(f"--judge needs the {INTERRUPTION} metric to be enabled")
        metrics = [
            m.with_judge(judge) if isinstance(m, InterruptionRobustnessMetric) else m
            for m in metrics
        ]
    return metrics


def _runnable_ids(registry: MetricRegistry) -> str:
    return ", ".join(i for i in registry.ids() if registry.get(i).kind in RUNNABLE_KINDS)


def _excerpt(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= EXCERPT_CHARS else flat[: EXCERPT_CHARS - 3] + "..."


def run_messages(
    messages: Sequence[Message],
    config: RunConfig,
    registry: MetricRegistry | None = None,
    source: str = "",
    judge: WrongTakeawayJudge | None = None,
) -> dict[str, Any]:
    registry = registry or default_registry()
    metrics = select_metrics(config, registry, judge)
    conversations = build_turns(messages)

    settings = config.metric_settings()
    turns_out: list[dict[str, Any]] = []
    for conv in conversations:
        context = replace(conv.context, config=settings)
        for turn in conv.turns:
            results: dict[str, dict[str, Any]] = {}
            weighted = total_weight = 0.0
            flagged_metrics: list[str] = []
            reasons: list[str] = []
            for metric in metrics:
                if not metric.applies_to(turn, context):
                    continue
                r = metric.score(turn, context)
                results[metric.id] = {
                    "score": r.score,
                    "flags": list(r.flags),
                    "evidence": [
                        {"start": s.start, "end": s.end, "text": s.text, "label": s.label}
                        for s in r.evidence
                    ],
                    "suggested_fix": r.suggested_fix,
                    "details": r.details,
                }
                w = config.weight(metric.id)
                weighted += w * r.score
                total_weight += w
                if r.score < config.threshold(metric.id):
                    flagged_metrics.append(metric.id)
                    reasons.append(f"{metric.id} {r.score:.2f} < {config.threshold(metric.id):.2f}")
            turns_out.append(
                {
                    "conversation_id": turn.conversation_id,
                    "turn_id": turn.turn_id,
                    "source_lines": list(turn.line_numbers),
                    "user_text": turn.user_text,
                    "text": turn.text,
                    "message_spans": [list(s) for s in turn.message_spans],
                    "flagged": bool(flagged_metrics),
                    "flagged_metrics": flagged_metrics,
                    "flag_reasons": reasons,
                    "min_metric_score": min((m["score"] for m in results.values()), default=None),
                    # secondary detail: the weighted mean of the metric scores
                    "score": round(weighted / total_weight, 4) if total_weight > 0 else None,
                    "metrics": results,
                }
            )

    scored = [t for t in turns_out if t["score"] is not None]
    if not scored:
        raise ConfigError("no assistant turns with text to score")
    flagged = [t for t in scored if t["flagged"]]
    flagged_share = round(len(flagged) / len(scored), 4)
    per_metric: dict[str, Any] = {}
    for metric in metrics:
        rows = [t["metrics"][metric.id]["score"] for t in turns_out if metric.id in t["metrics"]]
        th = config.threshold(metric.id)
        stats = describe(rows, [x < th for x in rows])
        stats["threshold"] = th
        stats["weight"] = config.weight(metric.id)
        per_metric[metric.id] = stats
    seconds = [
        t["metrics"]["spoken_duration"]["details"]["seconds"]
        for t in turns_out
        if "spoken_duration" in t["metrics"]
    ]

    interruption = [
        t["metrics"][INTERRUPTION]["details"] for t in turns_out if INTERRUPTION in t["metrics"]
    ]

    passed = flagged_share <= config.max_share_flagged
    fail_reasons = []
    if not passed:
        fail_reasons.append(
            f"{flagged_share:.0%} of turns flagged (allowed {config.max_share_flagged:.0%})"
        )

    worst = sorted(
        flagged, key=lambda t: (t["min_metric_score"], -len(t["flagged_metrics"]), t["score"])
    )
    worst_out = [
        {
            "conversation_id": t["conversation_id"],
            "turn_id": t["turn_id"],
            "min_metric_score": t["min_metric_score"],
            "flagged_metrics": t["flagged_metrics"],
            "score": t["score"],
            "flag_reasons": t["flag_reasons"],
            "flags": sorted({f for m in t["metrics"].values() for f in m["flags"]}),
            "excerpt": _excerpt(t["text"]),
        }
        for t in worst[: config.worst_turns]
    ]

    fixes = Counter(
        line
        for t in turns_out
        for m in t["metrics"].values()
        if m["suggested_fix"]
        for line in m["suggested_fix"].split("\n")
    )
    addendum = [{"line": line, "turns": n} for line, n in fixes.most_common()]

    return {
        "tool": "speakeval",
        "version": __version__,
        "notice": DISCLAIMER,
        "input": source,
        "config": config.as_dict(),
        "metrics": [{"id": m.id, "version": m.version, "kind": m.kind} for m in metrics],
        "judge": judge.report() if judge is not None else None,
        "summary": {
            "conversations": len(conversations),
            "turns": len(turns_out),
            "scored_turns": len(scored),
            "passed": passed,
            "fail_reasons": fail_reasons,
            "flagged_turns": len(flagged),
            "flagged_share": flagged_share,
            "max_share_flagged": config.max_share_flagged,
            "per_metric": per_metric,
            "turn_scores": describe([t["score"] for t in scored]),
            "spoken_seconds": describe_seconds(seconds),
            "interruption": summarize_interruption(interruption) if interruption else None,
        },
        "worst_turns": worst_out,
        "suggested_voice_prompt": addendum,
        "turns": turns_out,
    }


def format_summary(report: dict[str, Any], top_fixes: int = 5) -> str:
    s = report["summary"]
    o = s["turn_scores"]
    w = max([22, *(len(mid) + 2 for mid in s["per_metric"])])
    out = [
        f"speakeval run: {report['input']}",
        f"{s['scored_turns']} assistant turns in {s['conversations']} conversation(s), "
        f"{len(report['metrics'])} metrics",
        report["notice"],
        "",
        f"Flagged turns  {s['flagged_turns']}/{s['scored_turns']} ({s['flagged_share']:.0%})  "
        f"allowed {s['max_share_flagged']:.0%}  "
        "(a turn is flagged when any metric is below its threshold)",
        "",
        f"{'metric':<{w}}{'flagged':>9}{'share':>7}{'median':>8}{'p25':>7}{'p10':>7}",
    ]
    for mid, m in s["per_metric"].items():
        if m["n"] == 0:
            out.append(f"{mid:<{w}}  (never applied)")
            continue
        out.append(
            f"{mid:<{w}}{m['flagged']:>5}/{m['n']:<3}{m['share_flagged']:>7.0%}"
            f"{m['median']:>8.2f}{m['p25']:>7.2f}{m['p10']:>7.2f}"
        )
    out += [
        "",
        f"Turn score (mean of metric scores, secondary)  median {o['median']:.2f}  "
        f"p25 {o['p25']:.2f}  p10 {o['p10']:.2f}  min {o['min']:.2f}  mean {o['mean']:.2f}",
    ]
    d = s["spoken_seconds"]
    if d["n"]:
        out.append(
            f"Spoken seconds (estimate)  median {d['median']:.1f}  p75 {d['p75']:.1f}  "
            f"p90 {d['p90']:.1f}  max {d['max']:.1f}  total {d['total']:.0f}"
        )
    out += _interruption_lines(s.get("interruption"))
    out += _judge_lines(report.get("judge"))
    if report["worst_turns"]:
        out += ["", "Worst turns (lowest metric score first)"]
        for w in report["worst_turns"]:
            out.append(
                f"  {w['conversation_id']}#{w['turn_id']}  min {w['min_metric_score']:.2f}  "
                f"{len(w['flagged_metrics'])} metric(s) flagged [{', '.join(w['flags'])}]"
            )
            out.append(f"    {w['excerpt']}")
    if report["suggested_voice_prompt"]:
        out += ["", "Suggested voice-prompt lines (most frequent first)"]
        out += [f"  - {x['line']}" for x in report["suggested_voice_prompt"][:top_fixes]]
    out += ["", "PASS" if s["passed"] else "FAIL: " + "; ".join(s["fail_reasons"])]
    return "\n".join(out)


def _interruption_lines(ir: dict[str, Any] | None) -> list[str]:
    if not ir or not ir.get("turns"):
        return []
    n = ir["turns"]
    da = ir["direct_answer"]
    out = [
        "",
        "Interruption robustness (key facts first)",
        "  " + ir["notice"],
        f"  direct answer found {da['found']['turns']}/{n} ({da['found']['share']:.0%}), "
        f"not identified {da['not_identified']['turns']} ({da['not_identified']['share']:.0%}), "
        f"not expected {da['not_expected']['turns']} ({da['not_expected']['share']:.0%})",
    ]
    sa = ir["seconds_to_answer"]
    if sa["n"]:
        out.append(
            f"  seconds until the answer is heard  median {sa['median']:.1f}  "
            f"p75 {sa['p75']:.1f}  p90 {sa['p90']:.1f}  max {sa['max']:.1f}"
        )
    cov = [
        f"{k}s {d['median']:.2f}/{d['p25']:.2f}/{d['p10']:.2f}"
        for k, d in ir["coverage_at_seconds"].items()
        if d["n"]
    ]
    if cov:
        out.append("  key-fact coverage at (median/p25/p10)  " + "  ".join(cov))
    c = ir["cuts"]
    out.append(
        f"  cuts {c['total']}: risky {c['risky']['cuts']} ({c['risky']['share']:.0%}), "
        f"undetermined {c['undetermined']['cuts']} ({c['undetermined']['share']:.0%}), "
        f"safe {c['safe']['cuts']} ({c['safe']['share']:.0%})"
    )
    t = ir["turns_with_risky_cut"]
    out.append(
        "  turns with a risky cut  "
        + "  ".join(f"{sev} {t[sev]['turns']}/{n} ({t[sev]['share']:.0%})" for sev in t)
    )
    return out


def _judge_lines(j: dict[str, Any] | None) -> list[str]:
    if not j:
        return []
    out = [
        "",
        f"Wrong-takeaway judge (undetermined cuts only)  model {j['model']}  "
        f"endpoint {j['endpoint_type']}"
        + ("  (answers redacted before sending)" if j["redaction"] else ""),
        "  " + j["notice"],
        f"  calls {j['calls']}  cache hits {j['cache_hits']}  failures {j['failures']}  "
        f"retries {j['retries']}",
        f"  undetermined cuts {j['undetermined_cuts']} -> {j['unique_requests']} distinct "
        f"request(s); misleading {j['misleading_cuts']}, not misleading "
        f"{j['not_misleading_cuts']}, still undetermined {j['left_undetermined_cuts']}",
    ]
    if j["refused_endpoint_down"]:
        out.append(
            f"  the endpoint stopped answering: {j['refused_endpoint_down']} request(s) were "
            "not sent; those cuts stay undetermined"
        )
    if j["refused_over_cap"]:
        out.append(
            f"  call cap reached: {j['refused_over_cap']} request(s) were not sent; those cuts "
            "stay undetermined (raise llm.max_calls)"
        )
    return out
