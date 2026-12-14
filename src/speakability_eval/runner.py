"""Score a log with the rule metrics and assemble the report."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from . import __version__
from .aggregate import describe, describe_seconds
from .config import ConfigError, RunConfig
from .metrics.base import Metric
from .metrics.registry import MetricRegistry, default_registry
from .schema import Message
from .scoring import DISCLAIMER
from .turns import build_turns

EXCERPT_CHARS = 120


def select_metrics(config: RunConfig, registry: MetricRegistry) -> list[Metric]:
    if config.enabled is None:
        ids = [i for i in registry.ids() if registry.get(i).kind == "rule"]
    else:
        ids = list(config.enabled)
    metrics: list[Metric] = []
    for mid in ids:
        if mid not in registry:
            raise ConfigError(f"unknown metric {mid!r} (known rule metrics: {_rule_ids(registry)})")
        metric = registry.get(mid)
        if metric.kind != "rule":
            raise ConfigError(f"metric {mid!r} is a {metric.kind} metric; only rule metrics run")
        metrics.append(metric)
    if not metrics:
        raise ConfigError("no rule metrics to run")
    for section, table in (("weights", config.weights), ("thresholds", config.thresholds)):
        for mid in table:
            if mid not in ids:
                raise ConfigError(f"{section}.{mid}: metric is not enabled or unknown")
    if not any(config.weight(m.id) > 0 for m in metrics):
        raise ConfigError("at least one enabled metric needs a weight above 0")
    return metrics


def _rule_ids(registry: MetricRegistry) -> str:
    return ", ".join(i for i in registry.ids() if registry.get(i).kind == "rule")


def _excerpt(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= EXCERPT_CHARS else flat[: EXCERPT_CHARS - 3] + "..."


def run_messages(
    messages: Sequence[Message],
    config: RunConfig,
    registry: MetricRegistry | None = None,
    source: str = "",
) -> dict[str, Any]:
    registry = registry or default_registry()
    metrics = select_metrics(config, registry)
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
        },
        "worst_turns": worst_out,
        "suggested_voice_prompt": addendum,
        "turns": turns_out,
    }


def format_summary(report: dict[str, Any], top_fixes: int = 5) -> str:
    s = report["summary"]
    o = s["turn_scores"]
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
        f"{'metric':<22}{'flagged':>9}{'share':>7}{'median':>8}{'p25':>7}{'p10':>7}",
    ]
    for mid, m in s["per_metric"].items():
        if m["n"] == 0:
            out.append(f"{mid:<22}  (never applied)")
            continue
        out.append(
            f"{mid:<22}{m['flagged']:>5}/{m['n']:<3}{m['share_flagged']:>7.0%}"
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
