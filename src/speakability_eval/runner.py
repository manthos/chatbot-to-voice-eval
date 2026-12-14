"""Score a log with the rule metrics and assemble the report."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from . import __version__
from .aggregate import describe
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

    turns_out: list[dict[str, Any]] = []
    for conv in conversations:
        for turn in conv.turns:
            results: dict[str, dict[str, Any]] = {}
            weighted = total_weight = 0.0
            reasons: list[str] = []
            for metric in metrics:
                if not metric.applies_to(turn, conv.context):
                    continue
                r = metric.score(turn, conv.context)
                results[metric.id] = {
                    "score": r.score,
                    "flags": list(r.flags),
                    "evidence": [
                        {"start": s.start, "end": s.end, "text": s.text, "label": s.label}
                        for s in r.evidence
                    ],
                    "suggested_fix": r.suggested_fix,
                }
                w = config.weight(metric.id)
                weighted += w * r.score
                total_weight += w
                if r.score < config.threshold(metric.id):
                    reasons.append(f"{metric.id} {r.score:.2f} < {config.threshold(metric.id):.2f}")
            score = round(weighted / total_weight, 4) if total_weight > 0 else None
            if score is not None and score < config.turn_threshold:
                reasons.insert(0, f"overall {score:.2f} < {config.turn_threshold:.2f}")
            turns_out.append(
                {
                    "conversation_id": turn.conversation_id,
                    "turn_id": turn.turn_id,
                    "source_lines": list(turn.line_numbers),
                    "user_text": turn.user_text,
                    "text": turn.text,
                    "message_spans": [list(s) for s in turn.message_spans],
                    "score": score,
                    "below_threshold": bool(reasons),
                    "below_reasons": reasons,
                    "metrics": results,
                }
            )

    scored = [t for t in turns_out if t["score"] is not None]
    if not scored:
        raise ConfigError("no assistant turns with text to score")
    overall = describe([t["score"] for t in scored], [t["below_threshold"] for t in scored])
    per_metric: dict[str, Any] = {}
    for metric in metrics:
        rows = [t["metrics"][metric.id]["score"] for t in turns_out if metric.id in t["metrics"]]
        th = config.threshold(metric.id)
        stats = describe(rows, [x < th for x in rows])
        stats["threshold"] = th
        stats["weight"] = config.weight(metric.id)
        per_metric[metric.id] = stats

    passed = (
        overall["median"] >= config.turn_threshold
        and overall["share_below"] <= config.max_share_below
    )
    fail_reasons = []
    if overall["median"] < config.turn_threshold:
        fail_reasons.append(f"median {overall['median']:.2f} < {config.turn_threshold:.2f}")
    if overall["share_below"] > config.max_share_below:
        fail_reasons.append(
            f"{overall['share_below']:.0%} of turns below threshold "
            f"(allowed {config.max_share_below:.0%})"
        )

    worst = sorted(scored, key=lambda t: (t["score"], -len(t["below_reasons"])))
    worst_out = [
        {
            "conversation_id": t["conversation_id"],
            "turn_id": t["turn_id"],
            "score": t["score"],
            "below_reasons": t["below_reasons"],
            "flags": sorted({f for m in t["metrics"].values() for f in m["flags"]}),
            "excerpt": _excerpt(t["text"]),
        }
        for t in worst[: config.worst_turns]
        if t["score"] < 1.0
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
            "overall": overall,
            "per_metric": per_metric,
        },
        "worst_turns": worst_out,
        "suggested_voice_prompt": addendum,
        "turns": turns_out,
    }


def format_summary(report: dict[str, Any], top_fixes: int = 5) -> str:
    s = report["summary"]
    o = s["overall"]
    out = [
        f"speakeval run: {report['input']}",
        f"{s['scored_turns']} assistant turns in {s['conversations']} conversation(s), "
        f"{len(report['metrics'])} metrics",
        report["notice"],
        "",
        f"Overall  median {o['median']:.2f}  p25 {o['p25']:.2f}  p10 {o['p10']:.2f}  "
        f"min {o['min']:.2f}  mean {o['mean']:.2f}  "
        f"below threshold {o['below_threshold']}/{o['n']} ({o['share_below']:.0%})",
        "",
        f"{'metric':<20}{'n':>4}{'median':>8}{'p25':>7}{'p10':>7}{'below':>7}",
    ]
    for mid, m in s["per_metric"].items():
        if m["n"] == 0:
            out.append(f"{mid:<20}{0:>4}  (never applied)")
            continue
        out.append(
            f"{mid:<20}{m['n']:>4}{m['median']:>8.2f}{m['p25']:>7.2f}{m['p10']:>7.2f}"
            f"{m['below_threshold']:>5}/{m['n']}"
        )
    if report["worst_turns"]:
        out += ["", "Worst turns"]
        for w in report["worst_turns"]:
            out.append(
                f"  {w['conversation_id']}#{w['turn_id']}  {w['score']:.2f}  "
                f"[{', '.join(w['flags'])}]"
            )
            out.append(f"    {w['excerpt']}")
    if report["suggested_voice_prompt"]:
        out += ["", "Suggested voice-prompt lines (most frequent first)"]
        out += [f"  - {x['line']}" for x in report["suggested_voice_prompt"][:top_fixes]]
    out += ["", "PASS" if s["passed"] else "FAIL: " + "; ".join(s["fail_reasons"])]
    return "\n".join(out)
