"""chart: the rows come from the compare report; rendering needs matplotlib (optional)."""

import copy
import json
import struct

import pytest

from speakability_eval import chart
from speakability_eval.answers import meta_path
from speakability_eval.chart import ChartError, chart_data
from speakability_eval.cli import main


def block(n, fixed=0, suspected=0, kept=0, new=0, kind="rule"):
    """A report block from the parts of the after result: no longer flagged clean (fixed), no
    longer flagged with a suspected fact change, still flagged (kept) and newly flagged."""
    fb, fa = fixed + suspected + kept, kept + new
    return {
        "paired_turns": n,
        "flagged_before": fb,
        "flagged_after": fa,
        "share_before": round(fb / n, 4) if n else None,
        "share_after": round(fa / n, 4) if n else None,
        "fixed": fixed,
        "fixed_with_fact_change": suspected,
        "newly_flagged": new,
        "unchanged_flagged": kept,
        "kind": kind,
    }


def report(**extra):
    base = {
        "tool": "speakeval",
        "inputs": {"before": "runs/held-before.jsonl", "after": "runs/held-after.jsonl"},
        "judging": False,
        "pairing": {"paired": 30},
        "flagged_turns": block(30, fixed=4, suspected=11, kept=9, new=0),
        "flagged_turns_with_judges": None,
        "per_metric": {
            "markup": block(30, fixed=16, suspected=2, kept=2),
            "urls_and_codes": block(30, fixed=1, suspected=0, kept=5, new=0),
            "rich_elements": block(0),
        },
        "correctness_guard": {"rules_only_pairs": {"suspected": 2}},
        "judge": None,
    }
    base.update(extra)
    return base


def test_rows_are_the_overall_share_then_every_metric_with_paired_turns():
    data = chart_data(report(), "model-x")
    assert [r.label for r in data.rows] == [
        "Overall: any metric",
        "markup",
        "urls_and_codes",
    ]  # a metric with no paired turn has nothing to draw
    first = data.rows[0]
    assert (first.share_before, first.share_after, first.paired_turns) == (0.8, 0.3, 30)
    assert (first.suspected_fixed, first.clean_fixed, first.newly_flagged) == (11, 4, 0)
    assert data.paired_turns == 30 and data.answering_model == "model-x"
    assert data.judge_model is None
    assert (data.before_name, data.after_name) == ("held-before.jsonl", "held-after.jsonl")
    assert data.suspected_fact_changes == 2
    assert "not validated against human listeners" in data.notice


def test_with_judges_the_judge_model_and_the_overall_with_judges_row_appear():
    judged = report(
        judging=True,
        flagged_turns_with_judges=block(30, fixed=5, suspected=10, kept=10, new=2),
        per_metric={
            **report()["per_metric"],
            "conciseness_judge": block(28, fixed=1, suspected=2, kept=1, kind="judge"),
        },
        judge={"before": {"model": "judge-m"}, "after": {"model": "judge-m"}},
    )
    data = chart_data(judged, "model-x")
    assert data.judge_model == "judge-m"
    assert [r.label for r in data.rows][:2] == ["Overall: any metric", "Overall, with judges"]
    assert "conciseness_judge" in [r.label for r in data.rows]


def test_the_after_result_is_in_three_parts_that_add_up_to_the_flagged_before():
    data = chart_data(report(), "m")
    for row in data.rows:
        assert row.flagged_after - row.newly_flagged + row.suspected_fixed + row.clean_fixed == (
            row.flagged_before
        )
        assert row.share_suspected == row.suspected_fixed / row.paired_turns
        assert row.share_clean == row.clean_fixed / row.paired_turns
    markup = next(r for r in data.rows if r.label == "markup")
    assert (markup.flagged_after, markup.suspected_fixed, markup.clean_fixed) == (2, 2, 16)
    assert not any(r.with_model for r in data.rows)


def test_rows_with_judges_are_marked_as_counting_the_models_findings():
    judged = report(
        judging=True,
        flagged_turns_with_judges=block(30, fixed=5, suspected=10, kept=10, new=2),
        per_metric={
            **report()["per_metric"],
            "conciseness_judge": block(28, fixed=1, suspected=2, kept=1, kind="judge"),
        },
    )
    data = chart_data(judged, "m")
    assert {r.label for r in data.rows if r.with_model} == {
        "Overall, with judges",
        "conciseness_judge",
    }
    assert any("fact check of the model" in line for line in chart.footnote_lines(data))
    assert not any(
        "fact check of the model" in line
        for line in chart.footnote_lines(chart_data(report(), "m"))
    )


def test_the_footnote_says_what_the_overall_bars_show():
    data = chart_data(report(), "m")
    lines = chart.footnote_lines(data)
    assert "not a clean improvement" in lines[0]
    # the overall row: 4 clean, 11 suspected, 9 still flagged, 24 flagged before
    assert (
        "of 24 turns flagged before: 9 still flagged, 11 no longer flagged with a suspected fact "
        "change, 4 no longer flagged with none suspected" in lines[1]
    )
    assert "newly" not in lines[1]
    assert "in 2 (" in lines[2] and "30 paired turns" in lines[2]
    newly = report(flagged_turns=block(30, fixed=1, suspected=2, kept=3, new=4))
    assert "4 more are newly flagged" in chart.footnote_lines(chart_data(newly, "m"))[1]


def test_metrics_with_nothing_flagged_are_one_line_not_rows():
    quiet = report(
        per_metric={
            **report()["per_metric"],
            "structure": block(30),  # nothing flagged before or after
            "rich_elements": block(30),
        }
    )
    data = chart_data(quiet, "m")
    assert [r.label for r in data.rows] == ["Overall: any metric", "markup", "urls_and_codes"]
    assert data.quiet_metrics == ("rich_elements", "structure")
    assert any("rich_elements, structure" in line for line in chart.footnote_lines(data))


def test_title_and_note_default_and_override():
    assert chart_data(report(), "m").title == chart.DEFAULT_TITLE
    data = chart_data(report(), "m", title=" Custom ", note="Extra line.")
    assert data.title == "Custom"
    assert chart.footnote_lines(data)[-1] == "Extra line."


def test_a_report_whose_parts_do_not_add_up_is_refused_not_drawn():
    broken = report()
    broken["flagged_turns"]["fixed_with_fact_change"] += 1
    with pytest.raises(ChartError, match="do not add up"):
        chart_data(broken, "m")
    old = report()
    del old["per_metric"]["markup"]["fixed_with_fact_change"]
    with pytest.raises(ChartError, match="markup: the report has no fixed_with_fact_change"):
        chart_data(old, "m")


def test_the_answering_model_is_read_from_the_replay_settings_files(tmp_path):
    before, after = tmp_path / "b.jsonl", tmp_path / "a.jsonl"
    rep = report(inputs={"before": str(before), "after": str(after)})
    for path, model in ((before, "m1"), (after, "m1")):
        meta_path(path).write_text(json.dumps({"model": model}), encoding="utf-8")
    assert chart_data(rep).answering_model == "m1"
    meta_path(after).write_text(json.dumps({"model": "m2"}), encoding="utf-8")
    with pytest.raises(ChartError, match="--answering-model"):
        chart_data(rep)  # two models: the image would say something false
    assert chart_data(rep, "typed").answering_model == "typed"  # an explicit name wins
    meta_path(after).unlink()
    with pytest.raises(ChartError, match="answering model is unknown"):
        chart_data(rep)


def test_reports_that_cannot_be_charted_are_refused():
    with pytest.raises(ChartError, match="not a `speakeval compare` report"):
        chart_data({"summary": {}}, "m")
    empty = report(flagged_turns=block(0))
    with pytest.raises(ChartError, match="no paired turn"):
        chart_data(empty, "m")


def test_the_input_report_is_not_changed():
    rep = report()
    before = copy.deepcopy(rep)
    chart_data(rep, "m")
    assert rep == before


def test_cli_without_matplotlib_says_how_to_install_it(tmp_path, monkeypatch, capsys):
    import builtins

    real_import = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name.startswith("matplotlib"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    path = tmp_path / "compare.json"
    path.write_text(json.dumps(report()), encoding="utf-8")
    assert (
        main(["chart", str(path), "--out", str(tmp_path / "c.png"), "--answering-model", "m"]) == 2
    )
    assert "uv sync --extra chart" in capsys.readouterr().err


def test_cli_bad_input(tmp_path, capsys):
    out = str(tmp_path / "c.png")
    assert main(["chart", str(tmp_path / "missing.json"), "--out", out]) == 2
    assert "cannot read" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text("{nope", encoding="utf-8")
    assert main(["chart", str(bad), "--out", out]) == 2
    assert "not valid JSON" in capsys.readouterr().err
    run_report = tmp_path / "run.json"
    run_report.write_text(json.dumps({"summary": {}}), encoding="utf-8")
    assert main(["chart", str(run_report), "--out", out, "--answering-model", "m"]) == 2
    assert "not a `speakeval compare` report" in capsys.readouterr().err
    assert not (tmp_path / "c.png").exists()


def test_render_writes_a_png(tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "chart.png"
    chart.render(chart_data(report(), "model-x"), out)
    raw = out.read_bytes()
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    width, height = struct.unpack(">II", raw[16:24])
    assert width > 800 and height > 400


def test_cli_chart_end_to_end(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    path = tmp_path / "compare.json"
    path.write_text(json.dumps(report()), encoding="utf-8")
    out = tmp_path / "chart.svg"
    assert main(["chart", str(path), "--out", str(out), "--answering-model", "model-x"]) == 0
    assert "Chart:" in capsys.readouterr().out
    svg = out.read_text(encoding="utf-8")
    assert "not validated against human listeners" in svg.replace("\n", " ")
    assert "rules only" in svg and "model-x" in svg  # text is kept as text in svg
    flat = svg.replace("\n", " ")
    assert "not a clean improvement" in flat and "fact change suspected" in flat
