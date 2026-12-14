"""`chart`: draw the flagged share before and after from a `compare` report.

One horizontal pair of bars per row: the overall flagged share first (a turn counts as flagged
when any metric is under its threshold), then every metric that scored paired turns. The image
says how many turns were paired, which model wrote the answers, which model judged (or "rules
only"), where the two logs came from, how many paired turns the correctness guard suspects of a
changed fact, and that the scores are diagnostic and not validated against human listeners.

The figures are the ones in the report; nothing is recomputed. The plotting library
(matplotlib) is an optional dependency: `uv sync --extra chart`. Reading the report and building
the rows needs nothing; only `render` imports it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .answers import read_meta
from .scoring import DISCLAIMER

BEFORE_COLOR = "#257de0"  # categorical slots 1 and 2 of a validated light palette
AFTER_COLOR = "#f47230"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e6e6e6"


class ChartError(ValueError):
    """The report cannot be charted, or the plotting library is missing."""


@dataclass(frozen=True)
class Row:
    label: str
    paired_turns: int
    flagged_before: int
    flagged_after: int
    share_before: float
    share_after: float


@dataclass(frozen=True)
class ChartData:
    rows: list[Row]
    paired_turns: int
    answering_model: str
    judge_model: str | None  # None: rules only
    before_name: str
    after_name: str
    suspected_fact_changes: int  # paired turns the rules of the guard suspect of a changed fact
    notice: str = DISCLAIMER


def _row(label: str, block: dict[str, Any]) -> Row | None:
    n = block.get("paired_turns")
    sb, sa = block.get("share_before"), block.get("share_after")
    if not n or sb is None or sa is None:
        return None
    return Row(label, n, block["flagged_before"], block["flagged_after"], sb, sa)


def answering_model_from_inputs(report: dict[str, Any]) -> str | None:
    """The model that wrote the answers, read from the `replay` settings file next to each input
    log. None when a file is missing or the two logs were made by different models."""
    inputs = report.get("inputs")
    if not isinstance(inputs, dict):
        return None
    models = set()
    for side in ("before", "after"):
        meta = read_meta(inputs.get(side, ""))
        model = meta.get("model") if meta else None
        if not isinstance(model, str) or not model:
            return None
        models.add(model)
    return models.pop() if len(models) == 1 else None


def chart_data(report: dict[str, Any], answering_model: str | None = None) -> ChartData:
    """The rows and labels of the chart. `answering_model` overrides what the replay settings
    files say; with neither, raises ChartError rather than leave the model off the image."""
    if not isinstance(report, dict) or "per_metric" not in report or "flagged_turns" not in report:
        raise ChartError("not a `speakeval compare` report (no per_metric and flagged_turns)")
    model = (answering_model or "").strip() or answering_model_from_inputs(report)
    if not model:
        raise ChartError(
            "the answering model is unknown: the logs have no readable `.meta.json` file from "
            "`speakeval replay` next to them, or they name different models; pass "
            "--answering-model NAME"
        )
    rows: list[Row] = []
    overall = _row("Overall: any metric", report["flagged_turns"])
    if overall is None:
        raise ChartError("the report has no paired turn scored on both sides")
    rows.append(overall)
    with_judges = report.get("flagged_turns_with_judges")
    if with_judges and (r := _row("Overall, with judges", with_judges)):
        rows.append(r)
    for mid, block in report["per_metric"].items():
        if r := _row(mid, block):
            rows.append(r)
    judge_model = None
    if report.get("judging"):
        for side in ("before", "after"):
            side_report = (report.get("judge") or {}).get(side) or {}
            judge_model = judge_model or side_report.get("model")
        judge_model = judge_model or "a model (not named in the report)"
    inputs = report.get("inputs") or {}
    guard = report.get("correctness_guard") or {}
    return ChartData(
        rows=rows,
        paired_turns=report.get("pairing", {}).get("paired") or overall.paired_turns,
        answering_model=model,
        judge_model=judge_model,
        before_name=Path(str(inputs.get("before", "before"))).name,
        after_name=Path(str(inputs.get("after", "after"))).name,
        suspected_fact_changes=(guard.get("rules_only_pairs") or {}).get("suspected", 0),
    )


def render(data: ChartData, out: str | Path) -> None:
    """Write the chart as an image (the format follows the extension: .png, .svg, .pdf)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ChartError(
            "matplotlib is not installed; install the optional dependency with "
            "`uv sync --extra chart`"
        ) from exc

    n_rows = len(data.rows)
    fig_h = 2.6 + 0.62 * n_rows
    fig, ax = plt.subplots(figsize=(9.2, fig_h), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    bar_h, gap = 0.34, 0.02
    for i, row in enumerate(data.rows):
        for k, (share, count, color) in enumerate(
            (
                (row.share_before, row.flagged_before, BEFORE_COLOR),
                (row.share_after, row.flagged_after, AFTER_COLOR),
            )
        ):
            y = i + (k - 0.5) * (bar_h + gap)
            ax.barh(y, share * 100, height=bar_h, color=color, zorder=3)
            ax.text(
                share * 100 + 1.2,
                y,
                f"{share * 100:.0f}%  ({count} of {row.paired_turns})",
                va="center",
                ha="left",
                fontsize=8.5,
                color=INK,
            )
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([f"{r.label}\nn = {r.paired_turns}" for r in data.rows], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xticklabels([f"{t}%" for t in range(0, 101, 20)], fontsize=8.5, color=INK_SECONDARY)
    ax.set_xlabel("Share of paired turns flagged (lower is better)", fontsize=9, color=INK)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.tick_params(axis="x", color=GRID)
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=BEFORE_COLOR, label=f"before ({data.before_name})"),
            plt.Rectangle((0, 0), 1, 1, color=AFTER_COLOR, label=f"after ({data.after_name})"),
        ],
        loc="lower right",
        frameon=False,
        fontsize=8.5,
        labelcolor=INK,
    )

    judge = f"judge model: {data.judge_model}" if data.judge_model else "judges: rules only"
    top = 1 - 0.02
    fig.text(0.02, top, "Flagged turns, before and after", fontsize=13, weight="bold", color=INK)
    fig.text(
        0.02,
        top - 0.42 / fig_h,
        f"{data.paired_turns} paired turns  ·  answering model: {data.answering_model}  ·  {judge}",
        fontsize=9,
        color=INK_SECONDARY,
    )
    fig.text(
        0.02,
        0.02 + 0.30 / fig_h,
        f"Correctness guard (rules): a fact looks changed in {data.suspected_fact_changes} of "
        f"{data.paired_turns} paired turns; such turns are not counted as fixed.",
        fontsize=8,
        color=INK_SECONDARY,
    )
    fig.text(
        0.02,
        0.02,
        f"{data.notice} One run on each side shows no causal effect.",
        fontsize=8,
        color=INK_SECONDARY,
    )
    fig.subplots_adjust(left=0.27, right=0.97, top=1 - 0.85 / fig_h, bottom=1.05 / fig_h)
    try:
        fig.savefig(out, facecolor="white")
    except OSError as exc:
        raise ChartError(f"cannot write {exc.filename or out}: {exc.strerror}") from exc
    finally:
        plt.close(fig)
