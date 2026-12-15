"""`chart`: draw the flagged share before and after from a `compare` report.

One horizontal pair of bars per row: the overall flagged share first (a turn counts as flagged
when any metric is under its threshold), then every metric that scored paired turns. The before
bar is the flagged share. The after bar has three parts, so that a suspected fact change is never
drawn as a clean improvement: turns still flagged (newly flagged ones included), turns no longer
flagged where the rules of the correctness guard suspect a changed fact (hatched), and turns no
longer flagged with none suspected. The image says how many turns were paired, which model wrote
the answers, which model judged (or "rules only"), where the two logs came from, what the
overall row's parts are (the footnote is built from the same numbers as the bars), and that the
scores are diagnostic and not validated against human listeners.

The figures are the ones in the report; nothing is recomputed (the parts are checked to add
up, and a report whose parts do not is refused). The plotting library
(matplotlib) is an optional dependency: `uv sync --extra chart`. Reading the report and building
the rows needs nothing; only `render` imports it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .answers import read_meta
from .paths import ensure_parent
from .scoring import DISCLAIMER

BEFORE_COLOR = "#257de0"  # categorical slots 1 and 2 of a validated light palette
AFTER_COLOR = "#f47230"
SUSPECT_COLOR = "#b3541c"  # hatched: no longer flagged, but a fact change is suspected
CLEAN_COLOR = "#2a9d8f"  # no longer flagged, none suspected
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e6e6e6"


DEFAULT_TITLE = "Flagged turns, before and after"


class ChartError(ValueError):
    """The report cannot be charted, or the plotting library is missing."""


@dataclass(frozen=True)
class Row:
    label: str
    paired_turns: int
    flagged_before: int
    flagged_after: int  # still flagged: the turns flagged after, newly flagged ones included
    share_before: float
    share_after: float
    newly_flagged: int  # of flagged_after
    suspected_fixed: int  # no longer flagged, the guard suspects a changed fact
    clean_fixed: int  # no longer flagged, none suspected
    with_model: bool = False  # the suspicion includes the model's fact check

    @property
    def share_suspected(self) -> float:
        return self.suspected_fixed / self.paired_turns

    @property
    def share_clean(self) -> float:
        return self.clean_fixed / self.paired_turns


@dataclass(frozen=True)
class ChartData:
    rows: list[Row]
    paired_turns: int
    answering_model: str
    judge_model: str | None  # None: rules only
    before_name: str
    after_name: str
    suspected_fact_changes: int  # all paired turns the rules of the guard suspect, flagged or not
    notice: str = DISCLAIMER
    quiet_metrics: tuple[str, ...] = ()  # scored on paired turns, nothing flagged before or after
    title: str = DEFAULT_TITLE
    note: str = ""  # an extra footnote line, as given by the user


_PART_KEYS = ("fixed", "fixed_with_fact_change", "newly_flagged", "unchanged_flagged")


def _row(label: str, block: dict[str, Any], with_model: bool = False) -> Row | None:
    n = block.get("paired_turns")
    sb, sa = block.get("share_before"), block.get("share_after")
    if not n or sb is None or sa is None:
        return None
    missing = [k for k in _PART_KEYS if not isinstance(block.get(k), int)]
    if missing:
        raise ChartError(f"{label}: the report has no {', '.join(missing)} (an older report?)")
    fixed, suspected = block["fixed"], block["fixed_with_fact_change"]
    new, kept = block["newly_flagged"], block["unchanged_flagged"]
    fb, fa = block["flagged_before"], block["flagged_after"]
    if fixed + suspected + kept != fb or kept + new != fa:
        raise ChartError(f"{label}: the parts of the report do not add up to its flagged counts")
    return Row(label, n, fb, fa, sb, sa, new, suspected, fixed, with_model)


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


def chart_data(
    report: dict[str, Any],
    answering_model: str | None = None,
    title: str | None = None,
    note: str | None = None,
) -> ChartData:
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
    if with_judges and (r := _row("Overall, with judges", with_judges, with_model=True)):
        rows.append(r)
    quiet: list[str] = []
    for mid, block in report["per_metric"].items():
        if r := _row(mid, block, with_model=block.get("kind") == "judge"):
            if r.flagged_before == 0 and r.flagged_after == 0:
                quiet.append(mid)  # one line under the chart instead of an empty row
            else:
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
        quiet_metrics=tuple(quiet),
        title=(title or "").strip() or DEFAULT_TITLE,
        note=(note or "").strip(),
    )


def footnote_lines(data: ChartData) -> list[str]:
    """The text under the chart about the guard, built from the numbers of the overall row (the
    first one), so that it says what the bars show."""
    overall = data.rows[0]
    still = overall.flagged_after - overall.newly_flagged  # flagged before and after
    lines = [
        "Hatched = no longer flagged, but the guard rules suspect a changed fact: not a clean "
        "improvement.",
        f"Overall, of {overall.flagged_before} turns flagged before: {still} still flagged, "
        f"{overall.suspected_fixed} no longer flagged with a suspected fact change, "
        f"{overall.clean_fixed} no longer flagged with none suspected"
        + (f"; {overall.newly_flagged} more are newly flagged." if overall.newly_flagged else "."),
        f"Over all {overall.paired_turns} paired turns, flagged or not, the guard rules suspect a "
        f"changed fact in {data.suspected_fact_changes} (numbers, times, dates, codes, negations "
        f"and conditions only).",
    ]
    if any(r.with_model for r in data.rows):
        lines.append("Rows with judges also count the fact check of the model.")
    if data.quiet_metrics:
        lines.append(
            f"Nothing flagged before or after (n = {overall.paired_turns}): "
            + ", ".join(data.quiet_metrics)
            + "."
        )
    if data.note:
        lines.append(data.note)
    return lines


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
    notes = footnote_lines(data)
    fig_h = 3.1 + 0.62 * n_rows + 0.26 * len(notes)
    fig, ax = plt.subplots(figsize=(10.4, fig_h), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    bar_h, gap = 0.34, 0.02
    longest = 0.0
    for i, row in enumerate(data.rows):
        y_before = i - 0.5 * (bar_h + gap)
        y_after = i + 0.5 * (bar_h + gap)
        ax.barh(y_before, row.share_before * 100, height=bar_h, color=BEFORE_COLOR, zorder=3)
        ax.text(
            row.share_before * 100 + 1.2,
            y_before,
            f"{row.flagged_before} of {row.paired_turns} flagged",
            va="center",
            ha="left",
            fontsize=8.5,
            color=INK,
        )
        left = 0.0
        parts = (
            (row.flagged_after, row.share_after, dict(color=AFTER_COLOR)),
            (
                row.suspected_fixed,
                row.share_suspected,
                dict(facecolor="white", edgecolor=SUSPECT_COLOR, hatch="////", linewidth=1.0),
            ),
            (row.clean_fixed, row.share_clean, dict(color=CLEAN_COLOR)),
        )
        for count, share, style in parts:
            if count:
                ax.barh(y_after, share * 100, left=left, height=bar_h, zorder=3, **style)
            left += share * 100
        nothing = row.flagged_before == 0 and row.flagged_after == 0
        ax.text(
            left + 1.2,
            y_after,
            "0 flagged after"
            if nothing
            else f"{row.flagged_after} still flagged · {row.suspected_fixed} fact change "
            f"suspected · {row.clean_fixed} none suspected",
            va="center",
            ha="left",
            fontsize=8.5,
            color=INK,
        )
        longest = max(longest, left, row.share_before * 100)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([f"{r.label}\nn = {r.paired_turns}" for r in data.rows], fontsize=9)
    ax.invert_yaxis()
    step = 20 if longest > 40 else 10
    xmax = longest + 50  # room for the text beside the bars
    ticks = list(range(0, int(xmax) + 1, step))  # labelled across the whole plotted range
    ax.set_xlim(0, xmax)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t}%" for t in ticks], fontsize=8.5, color=INK_SECONDARY)
    ax.set_xlabel(
        "Share of paired turns (before: flagged; after: flagged, then no longer flagged)",
        fontsize=9,
        color=INK,
    )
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
            plt.Rectangle(
                (0, 0), 1, 1, color=AFTER_COLOR, label=f"after ({data.after_name}): still flagged"
            ),
            plt.Rectangle(
                (0, 0),
                1,
                1,
                facecolor="white",
                edgecolor=SUSPECT_COLOR,
                hatch="////",
                label="after: no longer flagged, fact change suspected",
            ),
            plt.Rectangle(
                (0, 0), 1, 1, color=CLEAN_COLOR, label="after: no longer flagged, none suspected"
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        labelcolor=INK,
    )

    judge = f"judge model: {data.judge_model}" if data.judge_model else "judges: rules only"
    top = 1 - 0.02
    fig.text(0.02, top, data.title, fontsize=13, weight="bold", color=INK)
    fig.text(
        0.02,
        top - 0.42 / fig_h,
        f"{data.paired_turns} paired turns  ·  answering model: {data.answering_model}  ·  {judge}",
        fontsize=9,
        color=INK_SECONDARY,
    )
    base = 0.02 + 0.30 / fig_h
    for k, line in enumerate(reversed(notes)):
        fig.text(0.02, base + 0.24 * k / fig_h, line, fontsize=8, color=INK_SECONDARY)
    fig.text(
        0.02,
        0.02,
        f"{data.notice} One run on each side shows no causal effect.",
        fontsize=8,
        color=INK_SECONDARY,
    )
    bottom = (1.05 + 0.24 * len(notes) + 0.75) / fig_h
    fig.subplots_adjust(left=0.24, right=0.97, top=1 - 0.85 / fig_h, bottom=bottom)
    try:
        ensure_parent(out)
        fig.savefig(out, facecolor="white")
    except OSError as exc:
        raise ChartError(f"cannot write {exc.filename or out}: {exc.strerror}") from exc
    finally:
        plt.close(fig)
