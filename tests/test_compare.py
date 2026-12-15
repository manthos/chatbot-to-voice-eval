"""speakeval compare: pairing, per-metric deltas, the correctness guard next to them, the
judge options and the command line. All with fakes; no network."""

import json
import re
from pathlib import Path

import pytest

from fakes import CompareFake, entries, fact_check, finding
from speakability_eval import cli, guard
from speakability_eval.compare import (
    COMPARE_NOTICE,
    PairingError,
    compare_messages,
    format_comparison,
    pair_turns,
)
from speakability_eval.config import ConfigError, RunConfig
from speakability_eval.llm import LLMError
from speakability_eval.runner import run_messages
from speakability_eval.schema import Message, load_log

EXAMPLES = Path(__file__).parents[1] / "examples"
CLEAN = "Unplug it, wait a moment, and plug it back in."
URL = "See https://example.com/help/reset-your-router-today for the steps."
MARKUP = "**Steps** 😊\n- Unplug\n- Wait\n- Plug it back in"


def log(*convs):
    """convs: (conversation_id, [(question, answer), ...])"""
    rows, n = [], 0
    for cid, pairs in convs:
        for q, a in pairs:
            rows.append(Message(cid, "user", q, line_no=n + 1))
            rows.append(Message(cid, "assistant", a, line_no=n + 2))
            n += 2
    return rows


def one(answer, question="How do I reset it?", cid="c"):
    return log((cid, [(question, answer)]))


def compare(before, after, config=None, **kw):
    return compare_messages(before, after, config or RunConfig(), **kw)


def example_report(**kw):
    return compare(load_log(EXAMPLES / "before.jsonl"), load_log(EXAMPLES / "after.jsonl"), **kw)


# --- the examples --------------------------------------------------------------------------


def test_the_example_logs_show_a_fixed_a_newly_flagged_and_a_planted_fact_change():
    r = example_report()
    flagged = r["flagged_turns"]
    assert flagged["paired_turns"] == 6
    assert (flagged["flagged_before"], flagged["flagged_after"]) == (3, 2)
    assert flagged["fixed"] == 1 and flagged["newly_flagged"] == 1
    assert flagged["fixed_with_fact_change"] == 1  # the appointment: voice fixed, room changed
    assert flagged["unchanged"] == 3 and flagged["unchanged_flagged"] == 1
    assert [t["conversation_id"] for t in r["newly_flagged_turns"]] == ["pricing-1"]
    assert [t["conversation_id"] for t in r["fixed_turns"]] == ["reset-1"]
    assert [t["conversation_id"] for t in r["fixed_with_fact_change_turns"]] == ["appointment-1"]
    g = r["correctness_guard"]
    assert g["suspected_pairs"] == 1 and g["undetermined_pairs"] == 0 and g["ok_pairs"] == 5
    (t,) = g["turns"]
    assert t["conversation_id"] == "appointment-1"
    assert [(f["before"], f["after"]) for f in t["findings"]] == [("12", "fourteen")]
    json.dumps(r)  # fully serialisable


def test_the_example_pairs_with_equivalent_forms_are_not_suspected():
    r = example_report()
    suspected = {t["conversation_id"] for t in r["correctness_guard"]["turns"]}
    # 05/01/2026 and 14:30 became words, $12/month stayed, 9 a.m. became "nine in the morning"
    assert suspected == {"appointment-1"}


def test_notices_are_in_the_report_and_on_the_console():
    r = example_report()
    assert r["notice"].startswith("Scores are diagnostic and not validated against human listeners")
    assert r["compare_notice"] == COMPARE_NOTICE
    assert "no causal effect" in COMPARE_NOTICE and "multi-turn" in COMPARE_NOTICE
    text = format_comparison(r)
    assert r["notice"] in text and COMPARE_NOTICE in text
    assert "Correctness guard (separate from the voice result above)" in text
    assert "SUSPECTED" in text and "'12' became 'fourteen'" in text


# --- pairing -------------------------------------------------------------------------------


def test_turns_are_paired_by_conversation_and_position_and_user_text_must_match():
    before = log(("a", [("q1", CLEAN), ("q2", CLEAN)]), ("b", [("q", CLEAN)]))
    after = log(("a", [("q1", CLEAN), ("different", CLEAN)]), ("b", [("q", CLEAN)]))
    r = compare(before, after)
    p = r["pairing"]
    assert p["paired"] == 2  # a#0 and b#0
    (mismatch,) = p["mismatched_user_text"]
    assert (mismatch["conversation_id"], mismatch["turn_id"]) == ("a", 1)
    assert mismatch["before_user_text"] == "q2" and mismatch["after_user_text"] == "different"
    assert r["flagged_turns"]["paired_turns"] == 2  # the mismatched turn is not compared
    assert any("could not be paired" in w for w in r["warnings"])


def test_unmatched_turns_and_conversations_are_listed_not_paired():
    before = log(("a", [("q1", CLEAN), ("q2", CLEAN)]), ("only-before", [("q", CLEAN)]))
    after = log(("a", [("q1", CLEAN)]), ("only-after", [("q", CLEAN)]))
    p = compare(before, after)["pairing"]
    assert p["paired"] == 1 and (p["before_turns"], p["after_turns"]) == (3, 2)
    assert {(e["conversation_id"], e["turn_id"], e["reason"]) for e in p["unmatched_before"]} == {
        ("a", 1, "after has no turn at this position"),
        ("only-before", 0, "conversation is not in after"),
    }
    assert [(e["conversation_id"], e["reason"]) for e in p["unmatched_after"]] == [
        ("only-after", "conversation is not in before")
    ]


def test_user_text_is_compared_up_to_whitespace_only():
    r = compare(one(CLEAN, "How  do I\nreset it?"), one(CLEAN, "How do I reset it?"))
    assert r["pairing"]["paired"] == 1 and r["pairing"]["mismatched_user_text"] == []


def test_case_differences_in_the_user_text_are_a_mismatch():
    with pytest.raises(PairingError):
        compare(one(CLEAN, "How do I reset it?"), one(CLEAN, "how do i reset it?"))


def test_nothing_in_common_is_an_error():
    with pytest.raises(PairingError, match="no turn could be paired"):
        compare(one(CLEAN, cid="a"), one(CLEAN, cid="b"))


def test_pair_turns_works_on_report_turns():
    rb = run_messages(one(CLEAN), RunConfig())
    ra = run_messages(one(MARKUP), RunConfig())
    pairing = pair_turns(rb["turns"], ra["turns"])
    assert len(pairing.pairs) == 1 and not pairing.mismatched


def test_a_log_with_nothing_to_score_names_the_side():
    empty = [Message("c", "user", "hi", line_no=1)]
    with pytest.raises(ConfigError, match="after log"):
        compare(one(CLEAN), empty)
    with pytest.raises(ConfigError, match="before log"):
        compare(empty, one(CLEAN))


# --- the voice comparison ------------------------------------------------------------------


def test_fixed_newly_flagged_and_unchanged_are_counted_per_metric_and_overall():
    before = log(
        ("fix", [("q", MARKUP)]),
        ("new", [("q", CLEAN)]),
        ("still", [("q", URL)]),
        ("fine", [("q", CLEAN)]),
    )
    after = log(
        ("fix", [("q", CLEAN)]),
        ("new", [("q", MARKUP)]),
        ("still", [("q", URL)]),
        ("fine", [("q", CLEAN)]),
    )
    r = compare(before, after)
    f = r["flagged_turns"]
    assert (f["flagged_before"], f["flagged_after"]) == (2, 2)
    assert (f["share_before"], f["share_after"], f["delta"]) == (0.5, 0.5, 0.0)
    assert (f["fixed"], f["newly_flagged"], f["unchanged"], f["unchanged_flagged"]) == (1, 1, 2, 1)
    markup = r["per_metric"]["markup"]
    assert (markup["flagged_before"], markup["flagged_after"], markup["delta"]) == (1, 1, 0.0)
    assert (markup["fixed"], markup["newly_flagged"], markup["unchanged"]) == (1, 1, 2)
    urls = r["per_metric"]["urls_and_codes"]
    assert (urls["fixed"], urls["newly_flagged"], urls["unchanged_flagged"]) == (0, 0, 1)
    assert urls["share_before"] == urls["share_after"] == 0.25
    assert [t["conversation_id"] for t in r["newly_flagged_turns"]] == ["new"]
    entry = r["newly_flagged_turns"][0]
    assert {m["metric"] for m in entry["metrics"]} >= {"markup"}
    assert entry["after_excerpt"].startswith("**Steps**") and entry["guard"] in ("ok", "suspected")
    assert [t["conversation_id"] for t in r["fixed_turns"]] == ["fix"]


def test_every_pair_lands_in_exactly_one_bucket():
    r = example_report()
    for row in (r["flagged_turns"], *r["per_metric"].values()):
        total = (
            row["fixed"] + row["fixed_with_fact_change"] + row["newly_flagged"] + row["unchanged"]
        )
        assert total == row["paired_turns"]


def test_the_delta_is_after_minus_before_and_signed_for_improvement():
    r = compare(one(MARKUP), one(CLEAN))
    assert r["flagged_turns"]["delta"] == -1.0
    assert r["per_metric"]["markup"]["delta"] == -1.0
    text = format_comparison(r)
    assert "pts" not in text  # a signed delta would count suspected fact changes as improvement
    assert "before: flagged 1/1 (100%)" in text and "no longer flagged, none suspected 1/1" in text


def test_only_metrics_scored_on_both_sides_count():
    before = one("Hello there, friend.", "Hi?", "a") + one(MARKUP, "Hi?", "b")
    # an element-only answer has no text, so only rich_elements scores it
    after = [
        Message("a", "user", "Hi?", line_no=1),
        Message("a", "assistant", "", line_no=2, elements=[{"type": "card"}]),
        Message("b", "user", "Hi?", line_no=3),
        Message("b", "assistant", CLEAN, line_no=4),
    ]
    r = compare(before, after)
    assert r["pairing"]["paired"] == 2
    assert r["per_metric"]["rich_elements"]["paired_turns"] == 2
    assert r["per_metric"]["markup"]["paired_turns"] == 1  # conversation a has no text after
    assert r["flagged_turns"]["paired_turns"] == 2
    # a: only rich_elements is common, and it flags the card after; b: markup flagged then clean
    assert r["flagged_turns"]["newly_flagged"] == 1 and r["flagged_turns"]["fixed"] == 1
    assert r["spoken_seconds"]["paired_turns"] == 1


def test_a_pair_with_no_common_metric_is_reported_not_counted():
    before = one("Hello there, friend.", "Hi?", "a") + one(CLEAN, "Hi?", "b")
    after = [
        Message("a", "user", "Hi?", line_no=1),
        Message("a", "assistant", "  ", line_no=2),  # nothing to say or show
        Message("b", "user", "Hi?", line_no=3),
        Message("b", "assistant", CLEAN, line_no=4),
    ]
    r = compare(before, after)
    assert r["flagged_turns"]["not_comparable"] == 1 and r["flagged_turns"]["paired_turns"] == 1
    assert any("no metric scored on both sides" in w for w in r["warnings"])
    # the guard still sees that the answer vanished
    assert r["correctness_guard"]["pairs"] == 2


def test_spoken_seconds_are_compared_over_the_pairs():
    long_ = " ".join(["word"] * 60) + "."
    r = compare(one(long_), one("Short answer."))
    s = r["spoken_seconds"]
    assert s["paired_turns"] == 1 and s["turns_shorter"] == 1 and s["turns_longer"] == 0
    assert s["before"]["max"] == 24.0 and s["after"]["max"] < 2
    assert s["delta"]["max"] == round(s["after"]["max"] - s["before"]["max"], 2)
    assert set(s["delta"]) == {"mean", "median", "p75", "p90", "max", "total"}
    assert "Spoken seconds" in format_comparison(r)


def test_both_logs_are_scored_with_one_config():
    config = RunConfig(enabled=("markup",), thresholds={"markup": 0.9})
    r = compare(one(MARKUP), one("A **bold** claim."), config)
    assert list(r["per_metric"]) == ["markup"] and r["per_metric"]["markup"]["threshold"] == 0.9
    assert r["config"] == config.as_dict()
    assert r["runs"]["before"]["flagged_turns"] == 1 and r["runs"]["after"]["flagged_turns"] == 1


def test_the_after_runs_voice_prompt_lines_are_suggested():
    r = compare(one(CLEAN), one(MARKUP))
    assert r["suggested_voice_prompt_source"] == "after"
    assert any("markdown" in x["line"] for x in r["suggested_voice_prompt"])
    assert compare(one(MARKUP), one(CLEAN))["suggested_voice_prompt"] == []


def test_a_small_sample_is_called_out():
    assert any("only 1 paired turns" in w for w in compare(one(CLEAN), one(CLEAN))["warnings"])


# --- the guard next to the voice result ----------------------------------------------------


def test_a_fact_change_stops_a_turn_counting_as_fixed_without_touching_the_shares():
    changed = compare(one(MARKUP + " Wait 30 seconds."), one("Wait 40 seconds."))
    kept = compare(one(MARKUP + " Wait 30 seconds."), one("Wait thirty seconds."))
    for r in (changed, kept):
        assert (r["flagged_turns"]["flagged_before"], r["flagged_turns"]["flagged_after"]) == (1, 0)
        assert r["flagged_turns"]["share_after"] == 0.0
    assert kept["flagged_turns"]["fixed"] == 1
    assert kept["flagged_turns"]["fixed_with_fact_change"] == 0
    assert changed["flagged_turns"]["fixed"] == 0
    assert changed["flagged_turns"]["fixed_with_fact_change"] == 1
    assert changed["per_metric"]["markup"]["fixed"] == 0
    assert changed["per_metric"]["markup"]["fixed_with_fact_change"] == 1
    assert [t["conversation_id"] for t in changed["fixed_with_fact_change_turns"]] == ["c"]
    assert changed["fixed_turns"] == []


def test_the_console_shows_the_after_result_in_three_parts_and_never_a_clean_delta():
    before = log(
        ("fixed", [("q", MARKUP + " Wait 30 seconds.")]),
        ("changed", [("q", MARKUP + " Wait 30 seconds.")]),
        ("changed2", [("q", MARKUP + " Wait 30 seconds.")]),
        ("still", [("q", MARKUP)]),
        ("new", [("q", CLEAN)]),
        ("calm", [("q", CLEAN)]),
    )
    after = log(
        ("fixed", [("q", "Wait thirty seconds.")]),
        ("changed", [("q", "Wait 40 seconds.")]),
        ("changed2", [("q", "Wait 50 seconds.")]),
        ("still", [("q", MARKUP)]),
        ("new", [("q", MARKUP)]),
        ("calm", [("q", CLEAN)]),
    )
    r = compare(before, after)
    f = r["flagged_turns"]
    assert (f["fixed"], f["fixed_with_fact_change"], f["newly_flagged"]) == (1, 2, 1)
    assert f["unchanged_flagged"] == 1
    text = format_comparison(r)
    assert "before: flagged 4/6 (67%)" in text
    assert "still flagged 2/6 (33%), 1 of them newly flagged" in text
    assert "no longer flagged, fact change suspected 2/6 (33%)" in text
    assert "no longer flagged, none suspected 1/6 (17%)" in text
    assert "not a clean improvement" in text
    # per metric: before, still, suspect, clean, new
    (row,) = [x for x in text.splitlines() if x.startswith("markup")]
    assert row.split() == ["markup", "6", "4", "2", "2", "1", "1"]
    assert "pts" not in text
    # the three parts and the turns that stayed flagged add up to the turns flagged before
    assert f["fixed"] + f["fixed_with_fact_change"] + f["unchanged_flagged"] == f["flagged_before"]


def test_undetermined_findings_do_not_block_a_fix():
    r = compare(one(MARKUP + " It is 5 km away."), one("It is five away."))
    assert r["correctness_guard"]["undetermined_pairs"] == 1
    assert r["flagged_turns"]["fixed"] == 1 and r["flagged_turns"]["fixed_with_fact_change"] == 0
    (t,) = r["correctness_guard"]["turns"]
    assert t["status"] == "undetermined" and t["findings"][0]["status"] == "undetermined"


def test_the_guard_summary_counts_statuses_and_kinds():
    before = log(
        ("same", [("q", CLEAN)]),
        ("ok", [("q", "Wait 30 seconds.")]),
        ("bad", [("q", "Wait 30 seconds, do not unplug it.")]),
        ("maybe", [("q", "Free if you are a member.")]),
    )
    after = log(
        ("same", [("q", CLEAN)]),
        ("ok", [("q", "Wait thirty seconds.")]),
        ("bad", [("q", "Wait 40 seconds, unplug it.")]),
        ("maybe", [("q", "Members get it free.")]),
    )
    g = compare(before, after)["correctness_guard"]
    assert (g["identical_pairs"], g["ok_pairs"], g["suspected_pairs"], g["undetermined_pairs"]) == (
        1,
        1,
        1,
        1,
    )
    assert g["findings_by_kind"]["number"]["suspected"] == 1
    assert g["findings_by_kind"]["negation"]["suspected"] == 1
    assert g["findings_by_kind"]["condition"]["undetermined"] == 1
    assert [t["status"] for t in g["turns"]] == ["suspected", "undetermined"]  # suspected first
    assert g["model_checked"] is False and g["suspected_by"] == {
        "rules": 1,
        "model": 0,
        "both": 0,
    }


# --- no network without --judge ------------------------------------------------------------


def test_without_judge_no_client_is_built(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise AssertionError("a client must not be built without --judge")

    monkeypatch.setattr(cli, "make_client", boom)
    out = tmp_path / "cmp.json"
    code = cli.main(
        [
            "compare",
            str(EXAMPLES / "before.jsonl"),
            str(EXAMPLES / "after.jsonl"),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["judge"] is None and report["judging"] is False
    assert report["flagged_turns_with_judges"] is None


# --- judges --------------------------------------------------------------------------------

SPEAK = "speakability_judge"


def speak_rating(rating=1):
    def judge(prompt):
        return entries(*[(int(i), rating) for i in re.findall(r"^Turn (\d+):", prompt, re.M)])

    return judge


def factory(guard_fn, judge=None, made=None):
    def make():
        client = CompareFake(judge=judge or speak_rating(), guard=guard_fn)
        if made is not None:
            made.append(client)
        return client

    return make


def judged_config(**kw):
    return RunConfig(enabled=("markup", SPEAK), **kw)


def test_the_model_fact_check_can_only_add_suspicion():
    before = log(("a", [("q", MARKUP + " Open on Monday.")]), ("b", [("q", CLEAN)]))
    after = log(("a", [("q", "Open on Monday.")]), ("b", [("q", "Unplug it, then plug it in.")]))
    made: list = []

    def guard_fn(payload):
        assert set(payload) == {"question", "before", "after"} and payload["question"] == "q"
        if payload["after"].startswith("Unplug it, then"):
            return fact_check(finding("missing", "wait a moment", before="wait a moment"))
        return fact_check()

    r = compare(before, after, judged_config(), client_factory=factory(guard_fn, made=made))
    assert len(made) == 3  # one client per log and one for the fact check
    g = r["correctness_guard"]
    assert g["model_checked"] is True and g["model_notice"]
    assert g["suspected_pairs"] == 1 and g["suspected_by"] == {"rules": 0, "model": 1, "both": 0}
    (t,) = g["turns"]
    assert t["conversation_id"] == "b" and t["model"]["missing"] == ["wait a moment"]
    assert 'model: missing wait a moment ("wait a moment")' in format_comparison(r)
    assert len(made[2].payloads) == 2 and made[0].payloads == [] and made[1].payloads == []
    assert r["judge"]["correctness_guard"]["pairs_checked"] == 2
    assert r["judge"]["before"]["model"] == "fake-model" and r["judge"]["after"]["calls"] >= 1
    assert r["flagged_turns_with_judges"] is not None


def test_a_model_suspicion_only_counts_in_the_figures_with_judges():
    before = one(MARKUP)
    after = one(CLEAN)
    claim = fact_check(finding("changed", "the wait", "Wait", "wait a moment"))
    r = compare(before, after, judged_config(), client_factory=factory(lambda p: claim))
    # without judges the turn is fixed: only the rules of the guard count there
    assert r["flagged_turns"]["fixed"] == 1 and r["flagged_turns"]["fixed_with_fact_change"] == 0
    assert r["per_metric"]["markup"]["fixed"] == 1
    assert r["per_metric"]["markup"]["fixed_with_fact_change"] == 0
    assert [t["conversation_id"] for t in r["fixed_turns"]] == ["c"]
    assert r["fixed_with_fact_change_turns"] == []
    # with judges the model's finding stops it counting as fixed
    wj = r["flagged_turns_with_judges"]
    assert wj["fixed"] == 0 and wj["fixed_with_fact_change"] == 1
    assert [t["conversation_id"] for t in r["fixed_with_fact_change_turns_with_judges"]] == ["c"]
    assert r["fixed_with_fact_change_turns_with_judges"][0]["guard_with_judges"] == "suspected"
    assert r["fixed_turns"][0]["guard"] == "ok"
    # the guard section shows both views
    g = r["correctness_guard"]
    assert g["suspected_pairs"] == 1 and g["rules_only_pairs"]["suspected"] == 0
    assert "The figures above without judges use the rules only." in format_comparison(r)
    calm = compare(before, after, judged_config(), client_factory=factory(lambda p: fact_check()))
    assert calm["flagged_turns"]["fixed"] == 1 and calm["flagged_turns_with_judges"]["fixed"] == 1
    assert calm["fixed_with_fact_change_turns_with_judges"] == []


def test_a_rule_finding_blocks_a_fix_in_both_views_and_the_model_never_clears_it():
    rule = compare(
        one(MARKUP + " Wait 30 seconds."),
        one("Wait 40 seconds."),
        judged_config(),
        client_factory=factory(lambda p: fact_check()),
    )
    assert rule["flagged_turns"]["fixed_with_fact_change"] == 1
    assert rule["flagged_turns_with_judges"]["fixed_with_fact_change"] == 1


def test_a_model_claim_with_a_quote_that_is_not_in_the_answer_changes_nothing():
    claim = fact_check(finding("missing", "the 30 day limit", before="within 30 days"))
    r = compare(one(MARKUP), one(CLEAN), judged_config(), client_factory=factory(lambda p: claim))
    assert r["flagged_turns_with_judges"]["fixed"] == 1
    assert r["correctness_guard"]["suspected_pairs"] == 0
    j = r["judge"]["correctness_guard"]
    assert j["findings_kept"] == 0 and j["findings_discarded"] == {"quote_not_found": 1}
    assert j["unsupported_claim_pairs"] == 1


def test_identical_answers_are_not_sent_to_the_model_and_failures_are_counted():
    before = log(("same", [("q", CLEAN)]), ("diff", [("q", "Wait 30 seconds.")]))
    after = log(("same", [("q", CLEAN)]), ("diff", [("q", "Wait thirty seconds.")]))
    made: list = []
    r = compare(
        before,
        after,
        judged_config(),
        client_factory=factory(lambda p: LLMError("down", "connection_error"), made=made),
    )
    assert len(made[2].payloads) == 1  # only the pair whose text differs
    g = r["correctness_guard"]
    assert g["model_unchecked"] == 1 and g["suspected_pairs"] == 0
    assert r["judge"]["correctness_guard"]["unchecked_pairs"] == 1
    assert r["judge"]["correctness_guard"]["failure_reasons"] == {"connection_error": 1}


def test_judge_metrics_count_only_where_both_sides_scored_them():
    odd = "Unplug it and plug it back in."
    before = log(("a", [("q", CLEAN)]), ("b", [("q", MARKUP)]))
    after = log(("a", [("q", CLEAN)]), ("b", [("q", odd)]))

    def after_skips_b(prompt):  # no ratings at all for the turn that says `odd`
        return "[]" if odd in prompt else speak_rating()(prompt)

    clients = iter([speak_rating(), after_skips_b])

    def make():
        judge = next(clients, speak_rating())
        return CompareFake(judge=judge, guard=lambda p: fact_check())

    r = compare(before, after, judged_config(), client_factory=make)
    row = r["per_metric"][SPEAK]
    assert row["kind"] == "judge" and row["paired_turns"] == 1
    assert any(SPEAK in w and "1 of 2 paired turns" in w for w in r["warnings"])
    assert r["per_metric"]["markup"]["paired_turns"] == 2  # rules still count both


def test_rule_metrics_use_their_rules_only_score_and_judge_flags_are_a_separate_view():
    before = one(CLEAN)
    after = one(CLEAN, "How do I reset it?")
    r = compare(
        before,
        after,
        judged_config(),
        client_factory=factory(lambda p: fact_check(), judge=speak_rating(0)),
    )
    # speakability 0 flags both turns with judges, so nothing changed there either
    assert r["flagged_turns"]["flagged_after"] == 0
    assert r["flagged_turns_with_judges"]["flagged_before"] == 1
    assert r["flagged_turns_with_judges"]["unchanged_flagged"] == 1
    assert r["per_metric"][SPEAK]["flagged_after"] == 1


def test_judge_only_newly_flagged_turns_are_marked():
    before = one(CLEAN)
    after = one("Unplug it. Then plug it back in.")

    def judge(prompt):
        bad = "Then plug" in prompt
        return entries(
            *[(int(i), 0 if bad else 1) for i in re.findall(r"^Turn (\d+):", prompt, re.M)]
        )

    r = compare(
        before, after, judged_config(), client_factory=factory(lambda p: fact_check(), judge=judge)
    )
    assert r["flagged_turns"]["newly_flagged"] == 0
    assert r["flagged_turns_with_judges"]["newly_flagged"] == 1
    (t,) = r["newly_flagged_turns"]
    assert t["only_with_judges"] is True and t["metrics"][0]["metric"] == SPEAK


# --- command line --------------------------------------------------------------------------


def write(path, messages):
    rows = [
        {"conversation_id": m.conversation_id, "role": m.role, "text": m.text} for m in messages
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return str(path)


def test_cli_prints_the_comparison_and_writes_json_and_addendum(tmp_path, capsys):
    out, add = tmp_path / "cmp.json", tmp_path / "add.txt"
    code = cli.main(
        [
            "compare",
            str(EXAMPLES / "before.jsonl"),
            str(EXAMPLES / "after.jsonl"),
            "--out",
            str(out),
            "--addendum",
            str(add),
        ]
    )
    text = capsys.readouterr().out
    assert code == 0  # compare reports; it does not pass or fail a run
    assert "speakeval compare:" in text and "Newly flagged turns (1)" in text
    assert f"Full report: {out}" in text and f"Voice-prompt addendum: {add}" in text
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["pairing"]["paired"] == 6 and report["correctness_guard"]["suspected_pairs"] == 1
    lines = add.read_text(encoding="utf-8").splitlines()
    assert lines and all(x.startswith("- ") for x in lines)
    assert [x[2:] for x in lines] == [x["line"] for x in report["suggested_voice_prompt"]]
    assert len(set(lines)) == len(lines)


def test_cli_with_judge_builds_one_client_per_part(monkeypatch, tmp_path, capsys):
    made: list = []

    def fake_make(config, allow_remote=False):
        made.append(allow_remote)
        return CompareFake(judge=speak_rating(), guard=lambda p: fact_check())

    monkeypatch.setattr(cli, "make_client", fake_make)
    cfg = tmp_path / "run.toml"
    cfg.write_text('[metrics]\nenabled = ["markup", "speakability_judge"]\n', encoding="utf-8")
    code = cli.main(
        [
            "compare",
            str(EXAMPLES / "before.jsonl"),
            str(EXAMPLES / "after.jsonl"),
            "--config",
            str(cfg),
            "--judge",
            "--allow-remote",
        ]
    )
    assert code == 0 and made == [True, True, True]
    text = capsys.readouterr().out
    assert "with judges" in text and "Judges (each log" in text and "fact check:" in text


def test_cli_errors_are_exit_2(tmp_path, capsys):
    good = write(tmp_path / "good.jsonl", one(CLEAN))
    other = write(tmp_path / "other.jsonl", one(CLEAN, cid="zzz"))
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n", encoding="utf-8")
    users_only = tmp_path / "users.jsonl"
    users_only.write_text(
        json.dumps({"conversation_id": "c", "role": "user", "text": "hi"}) + "\n", encoding="utf-8"
    )
    cases = [
        ([str(tmp_path / "missing.jsonl"), good], "cannot read"),
        ([bad, good], "line 1"),
        ([good, str(bad)], "line 1"),
        ([good, str(users_only)], "after log"),
        ([good, other], "no turn could be paired"),
        ([good, good, "--config", str(tmp_path / "nope.toml")], "cannot read"),
    ]
    for argv, message in cases:
        assert cli.main(["compare", *map(str, argv)]) == 2
        assert message in capsys.readouterr().err
    (tmp_path / "blocker").write_text("x", encoding="utf-8")  # a file cannot hold a folder
    assert cli.main(["compare", good, good, "--out", str(tmp_path / "blocker" / "o.json")]) == 2
    assert "cannot write" in capsys.readouterr().err


def test_cli_judge_setup_errors_are_exit_2(tmp_path, capsys):
    good = write(tmp_path / "good.jsonl", one(CLEAN))
    cfg = tmp_path / "remote.toml"
    cfg.write_text('[llm]\nbase_url = "https://api.example.com/v1"\n', encoding="utf-8")
    # a remote endpoint needs --allow-remote; the client refuses before anything is sent
    assert cli.main(["compare", good, good, "--config", str(cfg), "--judge"]) == 2
    assert "--allow-remote" in capsys.readouterr().err


def test_the_guard_module_is_not_part_of_any_score():
    # the voice result is the same whether or not the answers' facts changed
    a = compare(one(MARKUP + " Wait 30 seconds."), one("Wait 40 seconds."))
    b = compare(one(MARKUP + " Wait 30 seconds."), one("Wait thirty seconds."))
    assert a["per_metric"].keys() == b["per_metric"].keys()
    for mid in a["per_metric"]:
        for key in ("flagged_before", "flagged_after", "share_before", "share_after", "delta"):
            assert a["per_metric"][mid][key] == b["per_metric"][mid][key]
    assert a["runs"]["after"]["flagged_share"] == b["runs"]["after"]["flagged_share"]
    assert guard.SUSPECTED == "suspected"


# --- links are reported apart ---------------------------------------------------------------------


def test_removed_and_added_links_are_listed_apart_and_change_no_status():
    before = one("Fill in the form at https://example.com/form. Write to help@example.com.")
    after = one("Fill in the form. Write to help@example.com or see www.other.org.")
    r = compare(before, after)
    g = r["correctness_guard"]
    assert g["ok_pairs"] == 1 and g["suspected_pairs"] == 0 and g["undetermined_pairs"] == 0
    assert g["link_changes"] == [
        {
            "conversation_id": "c",
            "turn_id": 0,
            "removed": ["example.com/form"],
            "added": ["other.org"],
        }
    ]
    assert "links removed in 1 pair(s), added in 1" in format_comparison(r)


def test_no_link_line_when_links_did_not_change():
    r = compare(one(CLEAN), one(CLEAN + " Thanks."))
    assert r["correctness_guard"]["link_changes"] == []
    assert "links removed" not in format_comparison(r)


def test_fixed_entries_say_whether_the_turn_is_still_flagged():
    from pathlib import Path

    from speakability_eval.cli import main as cli_main

    examples = Path(__file__).parents[1] / "examples"
    import json
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "c.json"
        assert (
            cli_main(
                [
                    "compare",
                    str(examples / "before.jsonl"),
                    str(examples / "after.jsonl"),
                    "--out",
                    str(out),
                ]
            )
            == 0
        )
        report = json.loads(out.read_text(encoding="utf-8"))
    entries = report["fixed_turns"] + report["fixed_with_fact_change_turns"]
    assert entries and all(isinstance(e["still_flagged"], bool) for e in entries)
