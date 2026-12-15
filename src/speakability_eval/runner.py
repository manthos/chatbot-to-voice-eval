"""Score a log with the rule and simulation metrics and assemble the report."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from . import __version__
from .addendum import split_lines, voice_prompt_lines
from .aggregate import describe, describe_seconds
from .config import ConfigError, RunConfig
from .llm import LLMClient, client_report
from .metrics.base import Metric
from .metrics.builtin._conversation_judge import (
    NOTICE as CONVERSATION_JUDGE_NOTICE,
)
from .metrics.builtin._conversation_judge import (
    ConversationJudgeMetric,
    sample_turns,
)
from .metrics.builtin._wrong_takeaway import WrongTakeawayJudge
from .metrics.builtin.interruption_robustness import (
    InterruptionRobustnessMetric,
)
from .metrics.builtin.interruption_robustness import summarize as summarize_interruption
from .metrics.registry import MetricRegistry, default_registry
from .schema import Message
from .scoring import CONCISENESS_JUDGE, DISCLAIMER, SPEAKABILITY_JUDGE
from .turns import build_turns

INTERRUPTION = "interruption_robustness"

EXCERPT_CHARS = 120
OFFLINE_KINDS = ("rule", "simulation")  # deterministic and offline; judges need a model


def select_metrics(
    config: RunConfig,
    registry: MetricRegistry,
    judge: WrongTakeawayJudge | None = None,
    client: LLMClient | None = None,
) -> list[Metric]:
    """The metrics to run. Judge metrics run only when a client (or `judge`) is given."""
    judging = judge is not None or client is not None
    kinds = (*OFFLINE_KINDS, "judge") if judging else OFFLINE_KINDS
    if config.enabled is None:
        ids = [i for i in registry.ids() if registry.get(i).kind in kinds]
    else:
        ids = list(config.enabled)
    metrics: list[Metric] = []
    for mid in ids:
        if mid not in registry:
            raise ConfigError(f"unknown metric {mid!r} (known metrics: {_known_ids(registry)})")
        metric = registry.get(mid)
        if metric.kind not in kinds:
            raise ConfigError(f"metric {mid!r} is a judge metric; it runs only with --judge")
        metrics.append(metric)
    if not metrics:
        raise ConfigError("no metrics to run")
    for section, table in (("weights", config.weights), ("thresholds", config.thresholds)):
        for mid in table:
            if mid not in ids:
                raise ConfigError(f"{section}.{mid}: metric is not enabled or unknown")
    if not any(config.weight(m.id) > 0 for m in metrics):
        raise ConfigError("at least one enabled metric needs a weight above 0")
    if judging:
        if not any(m.id == INTERRUPTION or isinstance(m, ConversationJudgeMetric) for m in metrics):
            raise ConfigError(
                f"--judge needs the {INTERRUPTION}, {CONCISENESS_JUDGE} or {SPEAKABILITY_JUDGE} "
                "metric to be enabled"
            )
        if judge is not None:
            metrics = [
                m.with_judge(judge) if isinstance(m, InterruptionRobustnessMetric) else m
                for m in metrics
            ]
    return metrics


def _known_ids(registry: MetricRegistry) -> str:
    return ", ".join(registry.ids())


def _excerpt(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= EXCERPT_CHARS else flat[: EXCERPT_CHARS - 3] + "..."


def _result_dict(r: Any) -> dict[str, Any]:
    return {
        "score": r.score,
        "flags": list(r.flags),
        "evidence": [
            {"start": sp.start, "end": sp.end, "text": sp.text, "label": sp.label}
            for sp in r.evidence
        ],
        "suggested_fix": r.suggested_fix,
        "details": r.details,
    }


def _share(n: int, total: int) -> float:
    return round(n / total, 4) if total else 0.0


def run_messages(
    messages: Sequence[Message],
    config: RunConfig,
    registry: MetricRegistry | None = None,
    source: str = "",
    judge: WrongTakeawayJudge | None = None,
    client: LLMClient | None = None,
) -> dict[str, Any]:
    """Score a log. `client` (or a `judge` built on one) turns the judges on: the
    wrong-takeaway judge inside `interruption_robustness` and the conversation judges."""
    registry = registry or default_registry()
    if client is None and judge is not None:
        client = judge.client
    if judge is None and client is not None:
        judge = WrongTakeawayJudge(client)
    judging = client is not None
    metrics = select_metrics(config, registry, judge, client)
    conversations = build_turns(messages)

    conversation_judges: list[ConversationJudgeMetric] = []
    sampling: dict[str, Any] | None = None
    if client is not None and any(isinstance(m, ConversationJudgeMetric) for m in metrics):
        selected = sample_turns(conversations, config.judge_max_turns, config.judge_seed)
        bound: list[Metric] = []
        for m in metrics:
            if isinstance(m, ConversationJudgeMetric):
                m = m.bind(client, context_tokens=config.llm.context_tokens, selected=selected)
                conversation_judges.append(m)
            bound.append(m)
        metrics = bound
        for m in conversation_judges:
            m.prepare(conversations)
        eligible = sum(1 for c in conversations for t in c.turns if t.text.strip())
        sampling = {
            "max_turns": config.judge_max_turns,
            "seed": config.judge_seed,
            "eligible_turns": eligible,
            "judged_turns": eligible if selected is None else len(selected),
            "sampled": selected is not None,
        }

    settings = config.metric_settings()
    turns_out: list[dict[str, Any]] = []
    for conv in conversations:
        context = replace(conv.context, config=settings)
        for turn in conv.turns:
            results: dict[str, dict[str, Any]] = {}
            weighted = total_weight = 0.0
            flagged_metrics: list[str] = []
            reasons: list[str] = []
            judge_flagged: list[str] = []
            judge_reasons: list[str] = []
            unscored: dict[str, str] = {}
            for metric in metrics:
                if not metric.applies_to(turn, context):
                    if isinstance(metric, ConversationJudgeMetric):
                        if why := metric.unscored_reason(turn):
                            unscored[metric.id] = why
                    continue
                r = metric.score(turn, context)
                results[metric.id] = _result_dict(r)
                w = config.weight(metric.id)
                weighted += w * r.score
                total_weight += w
                th = config.threshold(metric.id)
                if r.score >= th:
                    continue
                note = f"{metric.id} {r.score:.2f} < {th:.2f}"
                # A judge never makes the deterministic result: a judge metric is judged
                # whole, and a rule metric a judge touched is read at its rules-only score.
                rules_score = r.details.get("score_without_judge", r.score)
                if metric.kind != "judge" and rules_score < th:
                    flagged_metrics.append(metric.id)
                    reasons.append(f"{metric.id} {rules_score:.2f} < {th:.2f}")
                else:
                    judge_flagged.append(metric.id)
                    judge_reasons.append(note)
            turns_out.append(
                {
                    "conversation_id": turn.conversation_id,
                    "turn_id": turn.turn_id,
                    "source_lines": list(turn.line_numbers),
                    "user_text": turn.user_text,
                    "text": turn.text,
                    "message_spans": [list(sp) for sp in turn.message_spans],
                    # without judges: deterministic, comparable across runs
                    "flagged": bool(flagged_metrics),
                    "flagged_metrics": flagged_metrics,
                    "flag_reasons": reasons,
                    # what judges added (a judge metric, or a judge's verdict on a cut)
                    "judge_flagged_metrics": judge_flagged,
                    "judge_flag_reasons": judge_reasons,
                    "judge_unscored": unscored,
                    "flagged_with_judges": bool(flagged_metrics or judge_flagged),
                    "min_metric_score": min((m["score"] for m in results.values()), default=None),
                    # secondary detail: the weighted mean of the metric scores
                    "score": round(weighted / total_weight, 4) if total_weight > 0 else None,
                    "metrics": results,
                }
            )

    scored = [t for t in turns_out if t["score"] is not None]
    if not scored:
        if judging and turns_out:
            raise ConfigError(
                "no turn was scored: the judges left every turn unscored"
                + (
                    f" (failed calls: {_reasons(client.stats.failure_reasons)})"
                    if client.stats.failure_reasons
                    else ""
                )
            )
        raise ConfigError("no assistant turns with text to score")
    flagged = [t for t in scored if t["flagged"]]
    flagged_with = [t for t in scored if t["flagged_with_judges"]]
    flagged_share = _share(len(flagged), len(scored))
    with_judges = (
        {"turns": len(flagged_with), "share": _share(len(flagged_with), len(scored))}
        if judging
        else None
    )
    per_metric: dict[str, Any] = {}
    for metric in metrics:
        rows = [t["metrics"][metric.id]["score"] for t in turns_out if metric.id in t["metrics"]]
        th = config.threshold(metric.id)
        stats = describe(rows, [x < th for x in rows])
        stats["threshold"] = th
        stats["weight"] = config.weight(metric.id)
        if isinstance(metric, ConversationJudgeMetric):
            stats["unscored"] = sum(metric.id in t["judge_unscored"] for t in scored)
        per_metric[metric.id] = stats
    seconds = [
        t["metrics"]["spoken_duration"]["details"]["seconds"]
        for t in turns_out
        if "spoken_duration" in t["metrics"]
    ]

    interruption = [
        t["metrics"][INTERRUPTION]["details"] for t in turns_out if INTERRUPTION in t["metrics"]
    ]

    decided_by = "with_judges" if judging and config.judges_decide_exit else "without_judges"
    deciding_share = with_judges["share"] if decided_by == "with_judges" else flagged_share
    passed = deciding_share <= config.max_share_flagged
    fail_reasons = []
    if not passed:
        which = " with judges" if decided_by == "with_judges" else ""
        fail_reasons.append(
            f"{deciding_share:.0%} of turns flagged{which} (allowed {config.max_share_flagged:.0%})"
        )

    # Worst turns follow the richer view: judge flags are included when judges ran.
    pool = flagged_with if judging else flagged
    worst = sorted(
        pool,
        key=lambda t: (
            t["min_metric_score"],
            -len(t["flagged_metrics"] + t["judge_flagged_metrics"]),
            t["score"],
        ),
    )
    worst_out = [
        {
            "conversation_id": t["conversation_id"],
            "turn_id": t["turn_id"],
            "min_metric_score": t["min_metric_score"],
            "flagged_metrics": [*t["flagged_metrics"], *t["judge_flagged_metrics"]],
            "score": t["score"],
            "flag_reasons": [*t["flag_reasons"], *t["judge_flag_reasons"]],
            "flags": sorted({f for m in t["metrics"].values() for f in m["flags"]}),
            "excerpt": _excerpt(t["text"]),
        }
        for t in worst[: config.worst_turns]
    ]

    addendum = voice_prompt_lines(
        [line for m in t["metrics"].values() for line in split_lines(m["suggested_fix"])]
        for t in turns_out
    )

    return {
        "tool": "speakeval",
        "version": __version__,
        "notice": DISCLAIMER,
        "input": source,
        "config": config.as_dict(),
        "metrics": [{"id": m.id, "version": m.version, "kind": m.kind} for m in metrics],
        "judge": _judge_report(client, judge, metrics, conversation_judges, sampling, config),
        "summary": {
            "conversations": len(conversations),
            "turns": len(turns_out),
            "scored_turns": len(scored),
            "passed": passed,
            "decided_by": decided_by,
            "fail_reasons": fail_reasons,
            # without judges: deterministic and comparable across runs
            "flagged_turns": len(flagged),
            "flagged_share": flagged_share,
            # with judges: None when no judge ran
            "with_judges": with_judges,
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


def _judge_report(
    client: LLMClient | None,
    wrong_takeaway: WrongTakeawayJudge | None,
    metrics: Sequence[Metric],
    conversation_judges: Sequence[ConversationJudgeMetric],
    sampling: dict[str, Any] | None,
    config: RunConfig,
) -> dict[str, Any] | None:
    if client is None:
        return None
    asks_cuts = any(isinstance(m, InterruptionRobustnessMetric) for m in metrics)
    out = (
        wrong_takeaway.report()
        if wrong_takeaway is not None and asks_cuts
        else {**client_report(client), "notice": CONVERSATION_JUDGE_NOTICE}
    )
    out["context_tokens"] = config.llm.context_tokens
    out["wrong_takeaway"] = asks_cuts
    out["conversation_judges"] = {m.id: m.report() for m in conversation_judges}
    out["sampling"] = sampling
    out["warnings"] = _judge_warnings(client, conversation_judges, config)
    return out


def _judge_warnings(
    client: LLMClient, judges: Sequence[ConversationJudgeMetric], config: RunConfig
) -> list[str]:
    ctx = config.llm.context_tokens
    out: list[str] = []
    for m in judges:
        r = m.report()
        u = r["unscored_turns"]
        if r["truncated_calls"]:
            out.append(
                f"{m.id}: {r['truncated_calls']} call(s) were cut by the model's context window "
                f"(the server's prompt token count fills it or is far below what was sent); "
                f"{u['prompt_truncated']} turn(s) are left unscored. Raise the context size on "
                f"the server (Ollama: PARAMETER num_ctx in a Modelfile) and set "
                f"llm.context_tokens to match."
            )
        if u["too_long"]:
            out.append(
                f"{m.id}: {u['too_long']} turn(s) do not fit a context of {ctx} tokens and were "
                "not sent; raise the context size and llm.context_tokens."
            )
        other = u["missing"] + u["invalid"] + u["null_rating"] + u["call_failed"]
        if other:
            out.append(
                f"{m.id}: {other} judged turn(s) are unscored (missing {u['missing']}, invalid "
                f"{u['invalid']}, null rating {u['null_rating']}, failed call {u['call_failed']})."
            )
    if judges and client.stats.usage_unreported:
        out.append(
            f"the server sent no prompt token count for {client.stats.usage_unreported} "
            "reply(ies), so a prompt cut by the context window could not be detected there."
        )
    return out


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
        f"Flagged turns  without judges {s['flagged_turns']}/{s['scored_turns']} "
        f"({s['flagged_share']:.0%})  allowed {s['max_share_flagged']:.0%}"
        + ("  <- decides the exit code" if s["decided_by"] == "without_judges" else "")
        + "  (a turn is flagged when any metric is below its threshold)",
    ]
    if s["with_judges"]:
        wj = s["with_judges"]
        out.append(
            f"{'':<15}with judges    {wj['turns']}/{s['scored_turns']} ({wj['share']:.0%})"
            + ("  <- decides the exit code" if s["decided_by"] == "with_judges" else "")
        )
    out += [
        "",
        f"{'metric':<{w}}{'flagged':>9}{'share':>7}{'median':>8}{'p25':>7}{'p10':>7}",
    ]
    for mid, m in s["per_metric"].items():
        unscored = f"  unscored {m['unscored']}" if m.get("unscored") else ""
        if m["n"] == 0:
            out.append(
                f"{mid:<{w}}  ({'no turn scored' if unscored else 'never applied'}){unscored}"
            )
            continue
        out.append(
            f"{mid:<{w}}{m['flagged']:>5}/{m['n']:<3}{m['share_flagged']:>7.0%}"
            f"{m['median']:>8.2f}{m['p25']:>7.2f}{m['p10']:>7.2f}{unscored}"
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
        extra = len(report["suggested_voice_prompt"]) - top_fixes
        if extra > 0:
            out.append(f"  ... and {extra} more in the addendum")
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
        f"Judges  model {j['model']}  endpoint {j['endpoint_type']}"
        + ("  (answers redacted before sending)" if j["redaction"] else ""),
        "  " + j["notice"],
        f"  calls {j['calls']}  cache hits {j['cache_hits']}  failures {j['failures']}"
        + (f" ({_reasons(j['failure_reasons'])})" if j["failure_reasons"] else "")
        + f"  retries {j['retries']}",
    ]
    if j["failure_reasons"].get("timeout") and j.get("timeout_seconds"):
        out.append(
            f"  {j['failure_reasons']['timeout']} call(s) timed out after "
            f"{j['timeout_seconds']:g} s: raise llm.timeout_seconds in the config, or use a "
            "smaller model"
        )
    if j["wrong_takeaway"]:
        out += [
            "  wrong-takeaway judge (undetermined cuts only): "
            f"{j['undetermined_cuts']} cut(s) -> {j['unique_requests']} distinct request(s); "
            f"misleading {j['misleading_cuts']}, not misleading {j['not_misleading_cuts']}, "
            f"still undetermined {j['left_undetermined_cuts']}"
        ]
    sampling = j.get("sampling")
    if sampling:
        out.append(
            f"  judged turns {sampling['judged_turns']} of {sampling['eligible_turns']}"
            + (
                f" (sample of at most {sampling['max_turns']}, seed {sampling['seed']})"
                if sampling["sampled"]
                else ""
            )
        )
    for mid, r in j.get("conversation_judges", {}).items():
        u = {k: v for k, v in r["unscored_turns"].items() if v and k != "not_sampled"}
        out.append(
            f"  {mid}: scored {r['scored_turns']} of {r['judged_turns']} judged turn(s) in "
            f"{r['calls']} call(s)"
            + (f"; unscored {_reasons(u)}" if u else "")
            + (f"; failed calls {_reasons(r['failure_reasons'])}" if r["failure_reasons"] else "")
        )
    if j["refused_endpoint_down"]:
        out.append(
            f"  the endpoint stopped answering: {j['refused_endpoint_down']} request(s) were "
            "not sent; those cuts and turns stay undetermined or unscored"
        )
    if j["refused_over_cap"]:
        out.append(
            f"  call cap reached: {j['refused_over_cap']} request(s) were not sent; those cuts "
            "and turns stay undetermined or unscored (raise llm.max_calls)"
        )
    out += [f"  WARNING: {w}" for w in j.get("warnings", [])]
    return out


def _reasons(counts: dict[str, int]) -> str:
    return ", ".join(f"{k} {v}" for k, v in counts.items())
