"""The guard check on synthetic pairs: the pairs are built so the right verdict is known, the
rules and a scripted model are scored against them, and the command prints the result. No
network: the model is a fake."""

import json
import re

import pytest

from fakes import CompareFake, fact_check, finding
from speakability_eval import cli, guard
from speakability_eval.guard_check import (
    CHANGED,
    EQUIVALENT,
    build_pairs,
    format_check,
    nothing_checked,
    run_check,
)
from speakability_eval.guard_judge import FactCheckJudge
from speakability_eval.llm import LLMError


def test_there_are_enough_pairs_of_each_kind_with_unique_ids():
    pairs = build_pairs()
    kinds = [p.expected for p in pairs]
    assert kinds.count(EQUIVALENT) >= 10 and kinds.count(CHANGED) >= 10
    assert len({p.id for p in pairs}) == len(pairs)
    assert all(p.before.strip() and p.after.strip() and p.before != p.after for p in pairs)
    assert all(p.id.startswith("same_") == (p.expected == EQUIVALENT) for p in pairs)
    assert [p.id for p in build_pairs()] == [p.id for p in pairs]  # a fixed order


def test_a_value_pair_differs_from_its_partner_only_in_the_value():
    by_id = {p.id: p for p in build_pairs()}
    same, changed = by_id["same_time"], by_id["changed_time"]
    assert same.before == changed.before == "Your appointment is at 14:30."
    assert same.after == "Your appointment is at two thirty p.m."
    assert changed.after == "Your appointment is at three thirty p.m."


def test_the_rules_pass_every_equivalent_pair_and_catch_every_changed_value():
    pairs = build_pairs()
    for p in pairs:
        status = guard.compare_text(p.before, p.after).status
        if p.expected == EQUIVALENT:
            assert status != guard.SUSPECTED, (p.id, p.before, p.after)
        elif p.id.startswith("changed_") and p.id[len("changed_") :] in _RULES_SEE:
            assert status == guard.SUSPECTED, (p.id, p.before, p.after)


# changed pairs the rules are expected to catch: numbers, times, dates, codes, negations,
# conditions. A changed name, place, direction, item or step with no number is for the model.
_RULES_SEE = {
    "time", "distance", "duration", "money", "date", "phone", "percent", "weight", "period",
    "temperature", "iso_date", "opening_hours", "flight", "slash_date", "step_dropped",
    "warning_dropped", "condition_dropped", "yes_to_no", "condition_added", "count_changed",
    "table_value_changed",
}  # fmt: skip


def test_the_rules_alone_have_no_false_alarm_and_miss_what_only_a_model_can_see():
    report = run_check(build_pairs(), None)
    v = report["views"]["rules"]
    assert report["model_checked"] is False and set(report["views"]) == {"rules"}
    assert v["false_alarms"] == [] and v["failures"] == []
    missed = {m.removeprefix("changed_") for m in v["misses"]}
    assert {"name_changed", "place_changed", "direction_changed", "item_changed"} <= missed
    assert not (missed & _RULES_SEE)
    assert v["equivalent_checked"] == report["equivalent_pairs"]
    assert v["miss_share"] == round(len(v["misses"]) / report["changed_pairs"], 4)


def judge_with(responder):
    return FactCheckJudge(CompareFake(guard=responder))


def whole_answers(payload):
    """A model that claims every pair changed, quoting both answers whole."""
    return fact_check(finding("changed", "something", payload["before"], payload["after"]))


def test_a_model_that_cries_wolf_with_real_quotes_still_gets_no_false_alarm_on_equal_values():
    report = run_check(build_pairs(), judge_with(whole_answers))
    rows = {r["id"]: r for r in report["results"]}
    for pid, r in rows.items():
        if pid.startswith("same_") and r["expected"] == EQUIVALENT and pid[5:] in _VALUE_IDS:
            assert r["suspected"]["model"] is False, pid
    assert report["views"]["model"]["misses"] == []  # it claims everything, so misses nothing
    discarded = report["judge"]["findings_discarded"]
    assert discarded.get("equivalent_form", 0) >= len(_VALUE_IDS)


_VALUE_IDS = {
    "time", "distance", "duration", "money", "date", "phone", "percent", "weight", "period",
    "temperature", "iso_date", "opening_hours", "flight", "slash_date",
}  # fmt: skip


def test_a_model_that_invents_its_quotes_is_ignored_and_the_rules_still_decide():
    def invented(payload):
        return fact_check(finding("missing", "a fact", before="a sentence nobody wrote"))

    report = run_check(build_pairs(), judge_with(invented))
    assert report["views"]["model"]["false_alarms"] == []
    assert len(report["views"]["model"]["misses"]) == report["changed_pairs"]
    assert report["views"]["rules_and_model"]["misses"] == report["views"]["rules"]["misses"]
    assert report["judge"]["findings_discarded"] == {"quote_not_found": report["pairs"]}
    assert report["judge"]["unsupported_claim_pairs"] == report["pairs"]


def test_a_model_that_sees_every_change_leaves_nothing_for_the_rules_to_miss():
    expected = {(p.before, p.after): p.expected for p in build_pairs()}

    def perfect(payload):
        if expected[(payload["before"], payload["after"])] == CHANGED:
            return whole_answers(payload)
        return fact_check()

    report = run_check(build_pairs(), judge_with(perfect))
    assert report["views"]["model"]["false_alarms"] == []
    assert report["views"]["model"]["misses"] == []
    combined = report["views"]["rules_and_model"]
    assert combined["false_alarms"] == [] and combined["misses"] == []
    assert combined["false_alarm_share"] == 0.0 and combined["miss_share"] == 0.0
    text = format_check(report)
    assert "rules + model" in text and "model alone" in text and "False alarms" not in text


def test_failed_calls_are_failures_not_misses_and_are_counted_by_reason():
    flaky = {"n": 0}

    def sometimes(payload):
        flaky["n"] += 1
        return LLMError("slow", "timeout") if flaky["n"] % 2 else fact_check()

    report = run_check(build_pairs(), judge_with(sometimes))
    model = report["views"]["model"]
    assert len(model["failures"]) == report["pairs"] // 2
    assert report["judge"]["failure_reasons"] == {"timeout": report["pairs"] // 2}
    # a failed call leaves the rules' verdict standing in the combined view
    combined = report["views"]["rules_and_model"]
    assert set(combined["failures"]) <= set(model["failures"])
    assert not nothing_checked(report)
    assert "timeout" in format_check(report)


def test_when_every_call_fails_nothing_was_checked():
    report = run_check(build_pairs(), judge_with(lambda p: LLMError("down", "connection_error")))
    assert nothing_checked(report)
    assert report["views"]["model"]["false_alarms"] == [] == report["views"]["model"]["misses"]
    assert "the model checked no pair" in format_check(report)
    assert not nothing_checked(run_check(build_pairs(), None))


def test_the_console_lists_false_alarms_and_misses_with_the_texts():
    def paranoid(payload):
        return fact_check(finding("added", "a thing", after=payload["after"].split(".")[0]))

    report = run_check(build_pairs(), judge_with(paranoid))
    text = format_check(report)
    assert "False alarms (rules + model)" in text and "suspected by model" in text
    assert re.search(r"same_\w+: ", text) and "before:" in text and "after:" in text
    assert report["notice"] in text and report["model_notice"] in text


# --- the command --------------------------------------------------------------------------------


def test_rules_only_needs_no_client_and_no_network(monkeypatch, capsys, tmp_path):
    def boom(*a, **k):
        raise AssertionError("no client may be built")

    monkeypatch.setattr(cli, "make_client", boom)
    out = tmp_path / "check.json"
    assert cli.main(["guard-check", "--rules-only", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "rules only" in text and "Misses (rules only)" in text and f"Full report: {out}" in text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["model_checked"] is False and data["views"]["rules"]["false_alarms"] == []
    assert len(data["results"]) == data["pairs"]


def test_the_command_uses_the_configured_model_and_prints_failed_calls(
    monkeypatch, capsys, tmp_path
):
    made = []

    def make(config, allow_remote=False):
        client = CompareFake(guard=lambda p: LLMError("slow", "timeout"), model=config.model)
        made.append((config, allow_remote, client))
        return client

    monkeypatch.setattr(cli, "make_client", make)
    cfg = tmp_path / "run.toml"
    cfg.write_text('[llm]\nmodel = "my-local-model"\ntimeout_seconds = 5\n', encoding="utf-8")
    code = cli.main(["guard-check", "--config", str(cfg)])
    text = capsys.readouterr().out
    assert code == 2  # every call failed: nothing was measured
    assert made[0][0].model == "my-local-model" and made[0][1] is False
    assert "failures 52 (timeout 52)" in text
    assert "model alone" in text and "WARNING: the model checked no pair" in text


def test_the_command_exits_0_when_the_model_answered(monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "make_client", lambda c, allow_remote=False: CompareFake(guard=lambda p: fact_check())
    )
    assert cli.main(["guard-check"]) == 0
    text = capsys.readouterr().out
    assert "Misses (rules + model)" in text  # a model that never objects misses the changes


def test_a_remote_endpoint_is_refused_without_allow_remote(capsys, tmp_path):
    cfg = tmp_path / "run.toml"
    cfg.write_text('[llm]\nbase_url = "https://models.example.com/v1"\n', encoding="utf-8")
    assert cli.main(["guard-check", "--config", str(cfg)]) == 2
    assert "allow-remote" in capsys.readouterr().err


def test_a_bad_config_or_output_path_is_exit_2(capsys, tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text("[llm]\nnonsense = 1\n", encoding="utf-8")
    assert cli.main(["guard-check", "--rules-only", "--config", str(bad)]) == 2
    (tmp_path / "blocker").write_text("x", encoding="utf-8")  # a file cannot hold a folder
    assert (
        cli.main(["guard-check", "--rules-only", "--out", str(tmp_path / "blocker" / "x.json")])
        == 2
    )
    assert "cannot write" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--allow-remote", "--rules-only"])
def test_the_parser_knows_the_flags(flag):
    args = cli.build_parser().parse_args(["guard-check", flag])
    assert args.func is cli._guard_check
