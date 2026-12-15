import json
from pathlib import Path

import pytest

from speakability_eval.aggregate import describe, describe_seconds, percentile
from speakability_eval.cli import main
from speakability_eval.config import ConfigError, RunConfig
from speakability_eval.runner import run_messages, select_metrics
from speakability_eval.schema import Message, load_log

SAMPLE = Path(__file__).parents[1] / "examples" / "sample.jsonl"
NOTICE = "Scores are diagnostic and not validated against human listeners"


def write_log(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return str(path)


def conv(i, answer, question="Question?"):
    return [
        {"conversation_id": f"c{i}", "role": "user", "text": question},
        {"conversation_id": f"c{i}", "role": "assistant", "text": answer},
    ]


GOOD = "Unplug it, wait half a minute, and plug it back in."
BAD = "**Steps**\n- Unplug\n- Wait\nSee https://example.com/reset-your-router-now"


def test_percentile_and_describe():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([0, 10], 25) == 2.5
    assert percentile([5], 10) == 5
    d = describe([1.0, 0.5, 0.0, 1.0], [False, False, True, False])
    assert d["median"] == 0.75 and d["min"] == 0.0 and d["share_flagged"] == 0.25
    assert d["p10"] < d["p25"] < d["median"]
    assert describe([]) == {"n": 0}


def test_describe_seconds():
    d = describe_seconds([10.0, 20.0, 30.0, 40.0])
    assert d["median"] == 25.0 and d["max"] == 40.0 and d["min"] == 10.0
    assert d["total"] == 100.0 and d["p75"] == 32.5 and d["p90"] == 37.0
    assert describe_seconds([]) == {"n": 0}


def test_report_shape_and_notice():
    report = run_messages(load_log(SAMPLE), RunConfig(), source="sample")
    assert report["notice"].startswith(NOTICE)
    assert [m["id"] for m in report["metrics"]] == [
        "interruption_robustness",
        "markup",
        "numbers_dates_units",
        "rich_elements",
        "spoken_duration",
        "structure",
        "urls_and_codes",
        "visual_references",
    ]
    s = report["summary"]
    assert s["turns"] == 3 and s["conversations"] == 2
    assert s["flagged_turns"] == 2 and s["flagged_share"] == round(2 / 3, 4)
    assert {"median", "p10", "p25", "mean", "min"} <= set(s["turn_scores"])
    assert {"flagged", "share_flagged", "median"} <= set(s["per_metric"]["markup"])
    assert {"n", "median", "p75", "p90", "max", "total"} <= set(s["spoken_seconds"])
    seconds = [t["metrics"]["spoken_duration"]["details"]["seconds"] for t in report["turns"]]
    assert s["spoken_seconds"]["max"] == max(seconds) and s["spoken_seconds"]["n"] == 3
    first = report["turns"][0]
    assert first["conversation_id"] == "demo-1" and first["turn_id"] == 0
    assert first["metrics"]["markup"]["evidence"][0]["text"]
    assert report["worst_turns"][0]["conversation_id"] == "demo-2"  # lowest metric score
    assert report["suggested_voice_prompt"]
    json.dumps(report)  # fully serialisable


def test_sample_fails_because_of_its_flagged_turns():
    report = run_messages(load_log(SAMPLE), RunConfig())
    assert report["summary"]["passed"] is False
    first, second, third = report["turns"]
    assert first["flagged"] and "urls_and_codes" in first["flagged_metrics"]
    assert any(r.startswith("urls_and_codes") for r in first["flag_reasons"])
    assert not second["flagged"] and second["flagged_metrics"] == []
    assert third["flagged_metrics"] == ["numbers_dates_units"]  # slash date and 24-hour time
    assert report["summary"]["per_metric"]["numbers_dates_units"]["flagged"] == 1


def test_flagging_ignores_the_mean_score():
    report = run_messages(load_log(SAMPLE), RunConfig())
    first = report["turns"][0]
    assert first["score"] > 0.7  # the mean alone would not make this turn look bad
    assert first["flagged"]  # a single metric under its threshold still flags it


def test_worst_turns_rank_by_lowest_metric_then_flag_count():
    rows = conv(0, "Wait. Go to www.example.com now.")  # url only: 0.65
    rows += conv(1, "Go to www.example.com now. Or mail a@example.com now.")  # url + email: 0.4
    rows += conv(2, "**Hi** \U0001f60a see https://example.com/a/b.")  # two metrics flagged
    rows += conv(3, GOOD)
    report = run_messages(rows_to_log(rows), RunConfig(max_share_flagged=1.0))
    worst = report["worst_turns"]
    assert [w["conversation_id"] for w in worst] == ["c1", "c2", "c0"]
    assert all(w["flagged_metrics"] for w in worst)  # unflagged turns are never listed
    assert worst[0]["min_metric_score"] <= worst[1]["min_metric_score"]


def test_worst_turns_break_ties_by_number_of_flagged_metrics():
    # same lowest score (0.65 for the URL), one versus two flagged metrics (markup at 0.70)
    one = "Go to www.example.com now."
    two = "Go to www.example.com now. Then **go** to the **office**."
    rows = conv(0, one) + conv(1, two)
    report = run_messages(rows_to_log(rows), RunConfig(max_share_flagged=1.0))
    mins = [w["min_metric_score"] for w in report["worst_turns"]]
    assert mins[0] == mins[1]
    assert [w["conversation_id"] for w in report["worst_turns"]] == ["c1", "c0"]


def test_weights_change_turn_score():
    log = load_log(SAMPLE)
    base = run_messages(log, RunConfig())["turns"][0]["score"]
    heavy = run_messages(log, RunConfig(weights={"urls_and_codes": 5.0}))["turns"][0]["score"]
    assert heavy < base


def test_enabled_subset_and_validation():
    log = load_log(SAMPLE)
    report = run_messages(log, RunConfig(enabled=("markup",)))
    assert list(report["turns"][0]["metrics"]) == ["markup"]
    with pytest.raises(ConfigError, match="unknown metric 'nope'"):
        select_metrics(RunConfig(enabled=("nope",)), _registry())
    with pytest.raises(ConfigError, match="not enabled"):
        run_messages(log, RunConfig(enabled=("markup",), weights={"structure": 2.0}))
    with pytest.raises(ConfigError, match="weight above 0"):
        run_messages(log, RunConfig(enabled=("markup",), weights={"markup": 0.0}))


def rows_to_log(rows):
    return [
        Message(
            line_no=i + 1,
            conversation_id=r["conversation_id"],
            role=r["role"],
            text=r["text"],
        )
        for i, r in enumerate(rows)
    ]


def _registry():
    from speakability_eval.metrics import default_registry

    return default_registry()


def test_judge_metrics_are_refused():
    from speakability_eval.metrics import Metric, MetricRegistry, MetricResult

    class J(Metric):
        id, version, kind, description = "j", "1", "judge", "needs an LLM"

        def score(self, turn, context):
            return MetricResult(1.0)

    reg = MetricRegistry()
    reg.register(J)
    with pytest.raises(ConfigError, match="judge metric; it runs only with --judge"):
        select_metrics(RunConfig(enabled=("j",)), reg)


def test_exit_0_when_few_turns_are_below(tmp_path, capsys):
    rows = [r for i in range(4) for r in conv(i, GOOD)] + conv(9, BAD)  # 1 of 5 below
    log = write_log(tmp_path / "a.jsonl", rows)
    out = tmp_path / "report.json"
    assert main(["run", log, "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert NOTICE in printed and "PASS" in printed and str(out) in printed
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["notice"].startswith(NOTICE)
    assert report["summary"]["flagged_turns"] == 1
    assert report["worst_turns"][0]["conversation_id"] == "c9"


def test_exit_1_when_share_below_exceeds_limit(tmp_path, capsys):
    log = write_log(
        tmp_path / "a.jsonl", [r for i in range(4) for r in conv(i, GOOD)] + conv(9, BAD)
    )
    cfg = tmp_path / "c.toml"
    cfg.write_text("[run]\nmax_share_flagged = 0.1\n", encoding="utf-8")
    assert main(["run", log, "--config", str(cfg)]) == 1
    printed = capsys.readouterr().out
    assert "FAIL" in printed and NOTICE in printed


def test_exit_1_when_every_turn_is_flagged(tmp_path):
    log = write_log(tmp_path / "a.jsonl", [r for i in range(3) for r in conv(i, BAD)])
    assert main(["run", log]) == 1


def test_pass_depends_only_on_flagged_share():
    # four of five turns are flagged, so the median is low, but the gate is the share alone
    rows = [r for i in range(4) for r in conv(i, BAD)] + conv(9, GOOD)
    log = rows_to_log(rows)
    assert run_messages(log, RunConfig())["summary"]["passed"] is False
    report = run_messages(log, RunConfig(max_share_flagged=0.8))
    assert report["summary"]["passed"] is True and report["summary"]["fail_reasons"] == []
    # a nearly clean run passes even though one turn scores very low
    rows = [r for i in range(9) for r in conv(i, GOOD)] + conv(9, BAD)
    assert run_messages(rows_to_log(rows), RunConfig(max_share_flagged=0.1))["summary"]["passed"]


def test_config_can_relax_the_gate(tmp_path):
    log = write_log(tmp_path / "a.jsonl", conv(0, GOOD) + conv(1, BAD))
    assert main(["run", log]) == 1
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        "[run]\nmax_share_flagged = 1.0\n[thresholds]\nurls_and_codes = 0.0\nstructure = 0.0\n",
        encoding="utf-8",
    )
    assert main(["run", log, "--config", str(cfg)]) == 0


def test_exit_2_on_bad_input(tmp_path, capsys):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"conversation_id": "a"}\n', encoding="utf-8")
    assert main(["run", str(bad)]) == 2
    assert "line 1" in capsys.readouterr().err
    assert main(["run", str(tmp_path / "missing.jsonl")]) == 2
    only_user = write_log(
        tmp_path / "u.jsonl", [{"conversation_id": "a", "role": "user", "text": "hi"}]
    )
    assert main(["run", only_user]) == 2
    assert "no assistant turns" in capsys.readouterr().err
    good = write_log(tmp_path / "g.jsonl", conv(0, GOOD))
    cfg = tmp_path / "c.toml"
    cfg.write_text('[metrics]\nenabled = ["nope"]\n', encoding="utf-8")
    assert main(["run", good, "--config", str(cfg)]) == 2
    assert "unknown metric 'nope'" in capsys.readouterr().err
    assert main(["run", good, "--config", str(tmp_path / "none.toml")]) == 2
    (tmp_path / "blocker").write_text("x", encoding="utf-8")  # a file cannot hold a folder
    assert main(["run", good, "--out", str(tmp_path / "blocker" / "r.json")]) == 2


def test_merged_assistant_messages_are_scored_as_one_turn(tmp_path):
    rows = [
        {"conversation_id": "a", "role": "user", "text": "q"},
        {"conversation_id": "a", "role": "assistant", "text": "Go to"},
        {"conversation_id": "a", "role": "assistant", "text": "www.example.com now."},
    ]
    report = run_messages(
        load_log(write_log(tmp_path / "m.jsonl", rows) and tmp_path / "m.jsonl"), RunConfig()
    )
    [turn] = report["turns"]
    assert turn["source_lines"] == [2, 3]
    ev = turn["metrics"]["urls_and_codes"]["evidence"][0]
    assert turn["text"][ev["start"] : ev["end"]] == "www.example.com"


def test_summary_says_how_many_more_lines_the_addendum_holds():
    from speakability_eval.runner import format_summary

    report = {"suggested_voice_prompt": [{"line": f"Line {i}", "turns": 1} for i in range(7)]}
    # only the voice-prompt block is read here; build the rest from a real run
    from pathlib import Path

    from speakability_eval.config import load_config
    from speakability_eval.runner import run_messages
    from speakability_eval.schema import load_log

    real = run_messages(
        load_log(str(Path(__file__).parents[1] / "examples" / "sample.jsonl")), load_config(None)
    )
    real["suggested_voice_prompt"] = report["suggested_voice_prompt"]
    text = format_summary(real)
    assert "  - Line 4" in text and "Line 5" not in text
    assert "... and 2 more in the addendum" in text
    real["suggested_voice_prompt"] = report["suggested_voice_prompt"][:5]
    assert "more in the addendum" not in format_summary(real)
