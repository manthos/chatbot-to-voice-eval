import json
from pathlib import Path

import pytest

from speakability_eval.aggregate import describe, percentile
from speakability_eval.cli import main
from speakability_eval.config import ConfigError, RunConfig
from speakability_eval.runner import run_messages, select_metrics
from speakability_eval.schema import load_log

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
    assert d["median"] == 0.75 and d["min"] == 0.0 and d["share_below"] == 0.25
    assert d["p10"] < d["p25"] < d["median"]
    assert describe([]) == {"n": 0}


def test_report_shape_and_notice():
    report = run_messages(load_log(SAMPLE), RunConfig(), source="sample")
    assert report["notice"].startswith(NOTICE)
    assert [m["id"] for m in report["metrics"]] == [
        "markup",
        "rich_elements",
        "structure",
        "urls_and_codes",
        "visual_references",
    ]
    s = report["summary"]
    assert s["turns"] == 3 and s["conversations"] == 2
    assert {"median", "p10", "p25", "mean", "min", "share_below"} <= set(s["overall"])
    first = report["turns"][0]
    assert first["conversation_id"] == "demo-1" and first["turn_id"] == 0
    assert first["metrics"]["markup"]["evidence"][0]["text"]
    assert report["worst_turns"][0]["turn_id"] == 0
    assert report["suggested_voice_prompt"]
    json.dumps(report)  # fully serialisable


def test_sample_fails_because_of_its_bad_turn():
    report = run_messages(load_log(SAMPLE), RunConfig())
    assert report["summary"]["passed"] is False
    bad = report["turns"][0]
    assert bad["below_threshold"]
    assert any(r.startswith("urls_and_codes") for r in bad["below_reasons"])
    assert not report["turns"][1]["below_threshold"]
    assert not report["turns"][2]["below_threshold"]


def test_one_bad_metric_cannot_hide_in_the_mean():
    report = run_messages(load_log(SAMPLE), RunConfig(turn_threshold=0.5))
    first = report["turns"][0]
    assert first["score"] >= 0.5  # the mean alone would pass it
    assert first["below_threshold"]  # a single metric under its threshold still counts


def test_weights_change_turn_score():
    log = load_log(SAMPLE)
    base = run_messages(log, RunConfig())["turns"][0]["score"]
    heavy = run_messages(log, RunConfig(weights={"urls_and_codes": 5.0}))["turns"][0]["score"]
    assert heavy < base


def test_enabled_subset_and_validation():
    log = load_log(SAMPLE)
    report = run_messages(log, RunConfig(enabled=("markup",)))
    assert list(report["turns"][0]["metrics"]) == ["markup"]
    with pytest.raises(ConfigError, match="unknown metric 'speakability_judge'"):
        select_metrics(RunConfig(enabled=("speakability_judge",)), _registry())
    with pytest.raises(ConfigError, match="not enabled"):
        run_messages(log, RunConfig(enabled=("markup",), weights={"structure": 2.0}))
    with pytest.raises(ConfigError, match="weight above 0"):
        run_messages(log, RunConfig(enabled=("markup",), weights={"markup": 0.0}))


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
    with pytest.raises(ConfigError, match="only rule metrics run"):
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
    assert report["summary"]["overall"]["below_threshold"] == 1
    assert report["worst_turns"][0]["conversation_id"] == "c9"


def test_exit_1_when_share_below_exceeds_limit(tmp_path, capsys):
    log = write_log(
        tmp_path / "a.jsonl", [r for i in range(4) for r in conv(i, GOOD)] + conv(9, BAD)
    )
    cfg = tmp_path / "c.toml"
    cfg.write_text("[run]\nmax_share_below = 0.1\n", encoding="utf-8")
    assert main(["run", log, "--config", str(cfg)]) == 1
    printed = capsys.readouterr().out
    assert "FAIL" in printed and NOTICE in printed


def test_exit_1_when_median_is_below_threshold(tmp_path):
    log = write_log(tmp_path / "a.jsonl", [r for i in range(3) for r in conv(i, BAD)])
    assert main(["run", log]) == 1


def test_config_can_relax_the_gate(tmp_path):
    log = write_log(tmp_path / "a.jsonl", conv(0, GOOD) + conv(1, BAD))
    assert main(["run", log]) == 1
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        "[run]\nmax_share_below = 1.0\nturn_threshold = 0.5\n[thresholds]\n"
        "urls_and_codes = 0.0\nstructure = 0.0\n",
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
    assert main(["run", good, "--out", str(tmp_path / "no_dir" / "r.json")]) == 2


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
