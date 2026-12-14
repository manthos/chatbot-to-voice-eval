"""chart: the rows come from the compare report; rendering needs matplotlib (optional)."""

import copy
import json
import struct

import pytest

from speakability_eval import chart
from speakability_eval.answers import meta_path
from speakability_eval.chart import ChartError, chart_data
from speakability_eval.cli import main


def block(n, fb, fa):
    return {
        "paired_turns": n,
        "flagged_before": fb,
        "flagged_after": fa,
        "share_before": round(fb / n, 4) if n else None,
        "share_after": round(fa / n, 4) if n else None,
    }


def report(**extra):
    base = {
        "tool": "speakeval",
        "inputs": {"before": "runs/held-before.jsonl", "after": "runs/held-after.jsonl"},
        "judging": False,
        "pairing": {"paired": 30},
        "flagged_turns": block(30, 24, 9),
        "flagged_turns_with_judges": None,
        "per_metric": {
            "markup": block(30, 20, 2),
            "urls_and_codes": block(30, 6, 5),
            "rich_elements": block(0, 0, 0),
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
    assert data.paired_turns == 30 and data.answering_model == "model-x"
    assert data.judge_model is None
    assert (data.before_name, data.after_name) == ("held-before.jsonl", "held-after.jsonl")
    assert data.suspected_fact_changes == 2
    assert "not validated against human listeners" in data.notice


def test_with_judges_the_judge_model_and_the_overall_with_judges_row_appear():
    judged = report(
        judging=True,
        flagged_turns_with_judges=block(30, 25, 12),
        per_metric={**report()["per_metric"], "conciseness_judge": block(28, 4, 1)},
        judge={"before": {"model": "judge-m"}, "after": {"model": "judge-m"}},
    )
    data = chart_data(judged, "model-x")
    assert data.judge_model == "judge-m"
    assert [r.label for r in data.rows][:2] == ["Overall: any metric", "Overall, with judges"]
    assert "conciseness_judge" in [r.label for r in data.rows]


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
    empty = report(flagged_turns=block(0, 0, 0))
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
