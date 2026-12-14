"""conciseness_judge and speakability_judge: scoring, matching by turn_id, batching,
truncation, sampling, and the two flagged shares. All with fakes; no network."""

import json
import re

import pytest

from fakes import ScriptedJudgeClient, entries
from speakability_eval import cli, scoring, templates
from speakability_eval.config import ConfigError, RunConfig, parse_config
from speakability_eval.llm import LLMError
from speakability_eval.metrics import default_registry
from speakability_eval.metrics.base import Context, Turn
from speakability_eval.metrics.builtin._conversation_judge import (
    ConcisenessJudgeMetric,
    SpeakabilityJudgeMetric,
    sample_turns,
)
from speakability_eval.runner import format_summary, run_messages, select_metrics
from speakability_eval.schema import Message
from speakability_eval.turns import build_turns

CONC, SPEAK = "conciseness_judge", "speakability_judge"
PLAIN = "Unplug it, wait half a minute, and plug it back in."


def log(*convs):
    """convs: (conversation_id, [(question, answer), ...])"""
    rows, n = [], 0
    for cid, pairs in convs:
        for q, a in pairs:
            rows.append(Message(cid, "user", q, line_no=n + 1))
            rows.append(Message(cid, "assistant", a, line_no=n + 2))
            n += 2
    return rows


def one(answer=PLAIN, question="How do I reset it?"):
    return log(("c", [(question, answer)]))


def ids_in(prompt):
    return [int(i) for i in re.findall(r"^Turn (\d+):", prompt, re.M)]


def rate(rating, modes=None):
    def responder(prompt):
        rows = [(i, rating, modes) if modes is not None else (i, rating) for i in ids_in(prompt)]
        return entries(*rows)

    return responder


def worst_case(prompt):
    """Rates 0 for speakability and 1 for conciseness: both flag every turn."""
    return rate(0 if "### Assistant Turns" in prompt else 1)(prompt)


def cfg(*enabled, **kw):
    """Always with markup, so a turn that no judge could score still counts as scored."""
    return RunConfig(enabled=tuple(dict.fromkeys(("markup", *enabled))), **kw)


def run(messages, client, *enabled, **kw):
    return run_messages(messages, cfg(*enabled, **kw), client=client)


def metric_of(report, tid=0, mid=CONC):
    return report["turns"][tid]["metrics"].get(mid)


# --- what the judges are ------------------------------------------------------------------------


def test_judge_metrics_are_registered_as_judges_and_apply_to_nothing_unbound():
    reg = default_registry()
    for cls in (ConcisenessJudgeMetric, SpeakabilityJudgeMetric):
        m = reg.get(cls.id)
        assert m.kind == "judge" and m.description
        turn = Turn("c", 0, "Some text.")
        assert m.applies_to(turn, Context(turns=(turn,))) is False


def test_they_use_the_vendored_prompts_unchanged():
    messages = one()
    client = ScriptedJudgeClient(rate(3))
    run(messages, client, CONC)
    turn = build_turns(messages)[0].turns[0]
    assert client.prompts == [templates.render_conciseness([templates.text_turn(turn)])]
    client = ScriptedJudgeClient(rate(1))
    run(messages, client, SPEAK)
    assert client.prompts == [templates.render_speakability([templates.text_turn(turn)])]


def test_a_turn_is_sent_with_its_own_id_and_the_users_words():
    messages = log(("c", [("first q", "first a"), ("second q", "second a")]))
    client = ScriptedJudgeClient(rate(3))
    run(messages, client, CONC)
    (prompt,) = client.prompts
    assert "Turn 0:\n- user: first q\n- assistant: first a" in prompt
    assert "Turn 1:\n- user: second q\n- assistant: second a" in prompt


# --- scores and thresholds -----------------------------------------------------------------------


def test_scoring_constants():
    assert scoring.SPEAKABILITY_RATING_SCORES == {0: 0.0, 1: 1.0}
    assert scoring.CONCISENESS_RATING_SCORES == {1: 0.0, 2: 0.5, 3: 1.0}
    assert scoring.CONCISENESS_JUDGE_THRESHOLD == 0.5
    c = RunConfig()
    assert c.threshold(CONC) == 0.5 and c.threshold(SPEAK) == scoring.DEFAULT_METRIC_THRESHOLD
    assert RunConfig(thresholds={CONC: 0.9}).threshold(CONC) == 0.9


@pytest.mark.parametrize(
    ("rating", "score", "flagged"), [(1, 0.0, True), (2, 0.5, False), (3, 1.0, False)]
)
def test_conciseness_ratings_map_to_scores_and_only_rating_one_flags(rating, score, flagged):
    report = run(one(), ScriptedJudgeClient(rate(rating)), CONC)
    m = metric_of(report)
    assert m["score"] == score and m["details"]["rating"] == rating
    turn = report["turns"][0]
    assert (CONC in turn["judge_flagged_metrics"]) is flagged


@pytest.mark.parametrize(("rating", "score"), [(0, 0.0), (1, 1.0)])
def test_speakability_ratings_map_to_scores_and_zero_flags(rating, score):
    report = run(one(), ScriptedJudgeClient(rate(rating)), SPEAK)
    assert metric_of(report, mid=SPEAK)["score"] == score
    assert (SPEAK in report["turns"][0]["judge_flagged_metrics"]) is (rating == 0)


def test_failure_modes_become_flags_and_voice_prompt_lines():
    modes = ["verbosity_or_filler", "over_enumeration_or_list_exhaustion", "made_up_mode"]
    report = run(one(), ScriptedJudgeClient(rate(1, modes)), CONC)
    m = metric_of(report)
    assert m["flags"] == ["verbosity_or_filler", "over_enumeration_or_list_exhaustion"]
    assert m["details"]["failure_modes"] == m["flags"]  # unknown modes are dropped
    assert m["details"]["explanation"] == "because 0"
    lines = [x["line"] for x in report["suggested_voice_prompt"]]
    assert any("filler" in x for x in lines) and any("lists" in x for x in lines)
    json.dumps(report)


def test_a_speakability_violation_suggests_a_voice_prompt_line():
    report = run(one("**Bold** answer"), ScriptedJudgeClient(rate(0)), SPEAK)
    assert any("plain spoken sentences" in x["line"] for x in report["suggested_voice_prompt"])


def test_judge_scores_are_part_of_the_turn_score_with_their_weight():
    messages = one()
    base = run_messages(messages, cfg())["turns"][0]["score"]
    both = run_messages(
        messages, cfg("markup", CONC, weights={CONC: 3.0}), client=ScriptedJudgeClient(rate(1))
    )
    assert base == 1.0 and both["turns"][0]["score"] == 0.25  # (1*1 + 3*0) / 4


# --- the judge metrics run only with --judge ---------------------------------------------------


def test_without_a_client_the_judges_do_not_run_and_cannot_be_enabled():
    reg = default_registry()
    ids = [m.id for m in select_metrics(RunConfig(), reg)]
    assert CONC not in ids and SPEAK not in ids
    report = run_messages(one(), RunConfig())
    assert report["judge"] is None and report["summary"]["with_judges"] is None
    with pytest.raises(ConfigError, match="runs only with --judge"):
        select_metrics(cfg(CONC), reg)


def test_with_a_client_they_run_by_default_next_to_the_others():
    client = ScriptedJudgeClient(rate(3))
    report = run_messages(one(), RunConfig(), client=client)
    assert {m["id"] for m in report["metrics"]} >= {
        CONC,
        SPEAK,
        "markup",
        "interruption_robustness",
    }
    assert len(client.prompts) == 2  # one call per judge for a one-turn conversation


def test_judge_needs_a_consumer_metric():
    with pytest.raises(ConfigError, match="conciseness_judge"):
        run(one(), ScriptedJudgeClient(rate(3)), "markup")


def test_judge_metric_alone_is_enough_for_judge_mode():
    report = run(one(), ScriptedJudgeClient(rate(3)), CONC)
    assert report["judge"]["wrong_takeaway"] is False
    assert report["judge"]["conversation_judges"][CONC]["scored_turns"] == 1


# --- one conversation per call, matched by turn_id --------------------------------------------


def test_one_call_per_conversation_with_only_its_own_text():
    messages = log(
        ("a", [("qa0", "answer alpha"), ("qa1", "answer beta")]), ("b", [("qb0", "answer gamma")])
    )
    client = ScriptedJudgeClient(rate(3))
    run(messages, client, SPEAK)
    assert len(client.prompts) == 2
    first, second = client.prompts
    assert "answer alpha" in first and "answer beta" in first and "answer gamma" not in first
    assert "answer gamma" in second and "answer alpha" not in second
    assert ids_in(first) == [0, 1] and ids_in(second) == [0]


def test_results_are_matched_by_turn_id_not_by_position():
    messages = log(("c", [("q", "zero"), ("q", "one"), ("q", "two")]))
    client = ScriptedJudgeClient(lambda p: entries((2, 1), (0, 3), (1, 2)))  # out of order
    report = run(messages, client, CONC)
    assert [metric_of(report, i)["details"]["rating"] for i in range(3)] == [3, 2, 1]


def test_the_same_turn_id_in_two_conversations_does_not_mix():
    messages = log(("a", [("q", "x")]), ("b", [("q", "y")]))
    ratings = iter([entries((0, 1)), entries((0, 3))])
    report = run(messages, ScriptedJudgeClient(lambda p: next(ratings)), CONC)
    assert [t["metrics"][CONC]["details"]["rating"] for t in report["turns"]] == [1, 3]


def test_a_turn_missing_from_the_reply_stays_unscored_and_is_counted():
    messages = log(("c", [("q", "zero"), ("q", "one"), ("q", "two")]))
    report = run(messages, ScriptedJudgeClient(lambda p: entries((0, 3), (2, 3))), CONC)
    assert CONC not in report["turns"][1]["metrics"]
    assert report["turns"][1]["judge_unscored"] == {CONC: "missing"}
    r = report["judge"]["conversation_judges"][CONC]
    assert r["scored_turns"] == 2 and r["unscored_turns"]["missing"] == 1
    assert report["summary"]["per_metric"][CONC]["unscored"] == 1
    assert report["summary"]["per_metric"][CONC]["n"] == 2
    assert "unscored 1" in format_summary(report)


@pytest.mark.parametrize(
    "bad",
    [
        {"turn_id": 0, "rating": 7},
        {"turn_id": 0, "rating": 0},  # 0 is not a conciseness rating
        {"turn_id": 0, "rating": "high"},
        {"turn_id": 0, "rating": True},
        {"turn_id": 0, "rating": 2.5},
        {"turn_id": 0},
        {"turn_id": 0, "rating": [3]},
    ],
)
def test_an_invalid_rating_leaves_the_turn_unscored(bad):
    report = run(one(), ScriptedJudgeClient(lambda p: json.dumps([bad])), CONC)
    assert report["turns"][0]["judge_unscored"] in ({CONC: "invalid"}, {CONC: "null_rating"})
    assert CONC not in report["turns"][0]["metrics"]
    r = report["judge"]["conversation_judges"][CONC]
    assert r["scored_turns"] == 0 and sum(r["unscored_turns"].values()) == 1


def test_a_null_rating_is_unscored_and_counted_separately():
    reply = json.dumps([{"turn_id": 0, "explanation": "", "failure_modes": [], "rating": None}])
    report = run(one(), ScriptedJudgeClient(lambda p: reply), CONC)
    assert report["turns"][0]["judge_unscored"] == {CONC: "null_rating"}
    assert report["judge"]["conversation_judges"][CONC]["unscored_turns"]["null_rating"] == 1


def test_two_answers_for_one_turn_are_not_trusted():
    report = run(one(), ScriptedJudgeClient(lambda p: entries((0, 3), (0, 1))), CONC)
    assert report["turns"][0]["judge_unscored"] == {CONC: "invalid"}


def test_entries_for_unknown_turns_are_ignored_and_counted():
    reply = entries((0, 3), (5, 1), (9, 1))
    report = run(one(), ScriptedJudgeClient(lambda p: reply), CONC)
    assert metric_of(report)["details"]["rating"] == 3
    assert report["judge"]["conversation_judges"][CONC]["unexpected_entries"] == 2


@pytest.mark.parametrize("tid", ["0", 0.0])
def test_a_turn_id_written_as_text_or_float_still_matches(tid):
    reply = json.dumps([{"turn_id": tid, "explanation": "", "rating": 3}])
    report = run(one(), ScriptedJudgeClient(lambda p: reply), CONC)
    assert metric_of(report)["score"] == 1.0


def test_a_single_object_or_a_wrapped_array_is_accepted():
    obj = json.dumps({"turn_id": 0, "explanation": "ok", "rating": 2, "failure_modes": []})
    assert metric_of(run(one(), ScriptedJudgeClient(lambda p: obj), CONC))["score"] == 0.5
    wrapped = json.dumps({"turns": json.loads(entries((0, 3)))})
    assert metric_of(run(one(), ScriptedJudgeClient(lambda p: wrapped), CONC))["score"] == 1.0


def test_thinking_and_fences_around_the_array_are_tolerated():
    raw = "I should rate it.\n</think>\n```json\n" + entries((0, 3)) + "\n```"
    assert metric_of(run(one(), ScriptedJudgeClient(lambda p: raw), CONC))["score"] == 1.0


def test_an_unparsable_reply_leaves_every_turn_unscored_with_the_reason_counted():
    messages = log(("c", [("q", "a"), ("q", "b")]))
    report = run(messages, ScriptedJudgeClient(lambda p: "I cannot rate this."), CONC)
    assert all(t["judge_unscored"] == {CONC: "call_failed"} for t in report["turns"])
    j = report["judge"]
    assert j["failures"] == 1 and j["failure_reasons"] == {"parse_error": 1}
    assert j["conversation_judges"][CONC]["failure_reasons"] == {"parse_error": 1}
    assert j["conversation_judges"][CONC]["failed_calls"] == 1
    # a failed judge changes nothing in the deterministic result
    assert (
        report["summary"]["flagged_share"]
        == run_messages(messages, cfg())["summary"]["flagged_share"]
    )


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (LLMError("HTTP 500", "http_500"), "http_500"),
        (LLMError("slow", "timeout"), "timeout"),
        (LLMError("empty", "empty_reply"), "empty_reply"),
    ],
)
def test_failed_calls_are_reported_by_reason(error, reason):
    report = run(one(), ScriptedJudgeClient(lambda p: error), CONC)
    assert report["judge"]["failure_reasons"] == {reason: 1}
    assert report["turns"][0]["judge_unscored"] == {CONC: "call_failed"}
    text = format_summary(report)
    assert reason in text and "unscored" in text


# --- splitting long conversations --------------------------------------------------------------


def long_log(n, size=200):
    return log(("c", [("q", f"{'word ' * (size // 5)}{i}") for i in range(n)]))


def test_a_conversation_that_does_not_fit_is_split_into_consecutive_calls():
    client = ScriptedJudgeClient(rate(1))
    report = run_messages(long_log(20), cfg(SPEAK, llm=_ctx(2048)), client=client)
    assert len(client.prompts) > 1
    seen = [ids_in(p) for p in client.prompts]
    assert [i for ids in seen for i in ids] == list(range(20))  # every turn once, in order
    assert all(ids == list(range(ids[0], ids[0] + len(ids))) for ids in seen)
    assert report["judge"]["conversation_judges"][SPEAK]["scored_turns"] == 20
    assert report["judge"]["conversation_judges"][SPEAK]["calls"] == len(client.prompts)


def test_a_conversation_that_fits_is_one_call():
    client = ScriptedJudgeClient(rate(1))
    run_messages(long_log(3), cfg(SPEAK, llm=_ctx(8192)), client=client)
    assert len(client.prompts) == 1


def test_every_batch_fits_the_window_by_the_pessimistic_estimate():
    client = ScriptedJudgeClient(rate(1))
    run_messages(long_log(30), cfg(SPEAK, llm=_ctx(2048)), client=client)
    for p in client.prompts:
        assert len(p) / scoring.BUDGET_CHARS_PER_TOKEN < 2048 * scoring.TRUNCATION_FILL_RATIO


def test_a_turn_too_long_for_the_window_is_not_sent_and_is_counted():
    messages = log(("c", [("q", "short"), ("q", "long " * 3000), ("q", "short again")]))
    client = ScriptedJudgeClient(rate(1))
    report = run_messages(messages, cfg(SPEAK, llm=_ctx(4096)), client=client)
    assert all("long long" not in p for p in client.prompts)
    assert report["turns"][1]["judge_unscored"] == {SPEAK: "too_long"}
    assert {i for p in client.prompts for i in ids_in(p)} == {0, 2}
    assert any("do not fit" in w for w in report["judge"]["warnings"])
    assert "WARNING" in format_summary(report)


def _ctx(tokens):
    from speakability_eval.llm import LLMConfig

    return LLMConfig(context_tokens=tokens)


# --- a prompt cut by the context window -------------------------------------------------------


def test_a_prompt_that_fills_the_window_leaves_its_turns_unscored_and_warns():
    messages = log(("c", [("q", "a"), ("q", "b")]))
    client = ScriptedJudgeClient(rate(1), tokens=lambda prompt: 4096)  # the server's ceiling
    report = run_messages(messages, cfg(SPEAK, CONC, llm=_ctx(4096)), client=client)
    assert all(t["metrics"].get(SPEAK) is None for t in report["turns"])
    assert all(t["judge_unscored"][SPEAK] == "prompt_truncated" for t in report["turns"])
    j = report["judge"]
    assert j["failure_reasons"].get("prompt_truncated", 0) >= 1
    assert j["conversation_judges"][SPEAK]["truncated_calls"] == 1
    assert any("context window" in w and "num_ctx" in w for w in j["warnings"])
    assert "WARNING" in format_summary(report)
    # nothing the model said about a cut prompt reached the scores
    assert report["summary"]["with_judges"]["turns"] == report["summary"]["flagged_turns"]


def test_a_prompt_counted_far_below_its_size_is_taken_as_cut():
    client = ScriptedJudgeClient(rate(1), tokens=lambda prompt: 300)
    report = run_messages(one(), cfg(CONC, llm=_ctx(32768)), client=client)
    assert report["turns"][0]["judge_unscored"] == {CONC: "prompt_truncated"}


def test_a_prompt_that_fits_is_scored_without_a_warning():
    client = ScriptedJudgeClient(rate(3), tokens=lambda prompt: len(prompt) // 4)
    report = run_messages(one(), cfg(CONC, llm=_ctx(8192)), client=client)
    assert metric_of(report)["score"] == 1.0 and report["judge"]["warnings"] == []


def test_a_server_that_reports_no_token_count_gets_a_warning_but_is_scored():
    client = ScriptedJudgeClient(rate(3), tokens=lambda prompt: None)
    report = run_messages(one(), cfg(CONC, llm=_ctx(8192)), client=client)
    assert metric_of(report)["score"] == 1.0
    assert any("no prompt token count" in w for w in report["judge"]["warnings"])


# --- sampling ---------------------------------------------------------------------------------


def many(n):
    return log(*[(f"c{i}", [("q", f"answer {i}")]) for i in range(n)])


def test_sample_turns_is_deterministic_and_bounded():
    convs = build_turns(many(20))
    a = sample_turns(convs, 5, seed=1)
    assert a == sample_turns(convs, 5, seed=1) and len(a) == 5
    assert a != sample_turns(convs, 5, seed=2)
    assert sample_turns(convs, 20, seed=1) is None and sample_turns(convs, None, seed=1) is None
    assert sample_turns(convs, 99, seed=1) is None


def test_the_choice_does_not_depend_on_which_other_turns_exist():
    small, large = build_turns(many(10)), build_turns(many(30))
    pick = sample_turns(large, 10, seed=7)
    keys = {(f"c{i}", 0) for i in range(10)}
    assert sample_turns(small, 5, seed=7) == set(
        sorted(
            keys,
            key=lambda k: __import__("hashlib").sha256(f"7\0{k[0]}\0{k[1]}".encode()).hexdigest(),
        )[:5]
    )
    assert len(pick) == 10


def test_at_most_max_turns_are_judged_and_the_report_says_how_many():
    client = ScriptedJudgeClient(rate(1))
    report = run_messages(many(12), cfg(CONC, SPEAK, judge_max_turns=4), client=client)
    s = report["judge"]["sampling"]
    assert s == {
        "max_turns": 4,
        "seed": scoring.DEFAULT_JUDGE_SEED,
        "eligible_turns": 12,
        "judged_turns": 4,
        "sampled": True,
    }
    for mid in (CONC, SPEAK):
        r = report["judge"]["conversation_judges"][mid]
        assert r["eligible_turns"] == 12 and r["judged_turns"] == 4 and r["scored_turns"] == 4
        assert r["unscored_turns"]["not_sampled"] == 8
    judged = [t for t in report["turns"] if CONC in t["metrics"]]
    assert len(judged) == 4
    assert all(
        t["judge_unscored"][CONC] == "not_sampled" for t in report["turns"] if t not in judged
    )
    # both judges see the same turns, and only they are in the prompts
    assert [t["turn_id"] for t in judged] and {t["conversation_id"] for t in judged} == {
        t["conversation_id"] for t in report["turns"] if SPEAK in t["metrics"]
    }
    assert sum(len(ids_in(p)) for p in client.prompts) == 8  # 4 turns x 2 judges
    assert "judged turns 4 of 12" in format_summary(report)


def test_the_same_seed_judges_the_same_turns_and_another_seed_others():
    def judged(seed):
        rep = run_messages(
            many(30),
            cfg(SPEAK, judge_max_turns=5, judge_seed=seed),
            client=ScriptedJudgeClient(rate(1)),
        )
        return [t["conversation_id"] for t in rep["turns"] if SPEAK in t["metrics"]]

    assert judged(3) == judged(3) and judged(3) != judged(4)


def test_without_a_limit_every_turn_is_judged():
    report = run_messages(many(6), cfg(SPEAK), client=ScriptedJudgeClient(rate(1)))
    assert report["judge"]["sampling"]["sampled"] is False
    assert report["judge"]["sampling"]["judged_turns"] == 6


def test_a_sampled_conversation_sends_only_its_sampled_turns():
    messages = log(("c", [(f"q{i}", f"answer number {i}") for i in range(10)]))
    client = ScriptedJudgeClient(rate(1))
    report = run_messages(messages, cfg(SPEAK, judge_max_turns=3), client=client)
    (prompt,) = client.prompts
    sent = ids_in(prompt)
    assert len(sent) == 3 and sent == sorted(sent)
    assert sent == [t["turn_id"] for t in report["turns"] if SPEAK in t["metrics"]]


# --- two flagged shares and the exit code -----------------------------------------------------


MIXED = log(("c", [("q", PLAIN), ("q", PLAIN + " Then wait."), ("q", "Fine."), ("q", "Done.")]))


def test_judges_add_flags_without_changing_the_deterministic_share():
    base = run_messages(MIXED, cfg("markup"))
    judged = run_messages(MIXED, cfg("markup", SPEAK, CONC), client=ScriptedJudgeClient(worst_case))
    s, b = judged["summary"], base["summary"]
    assert s["flagged_turns"] == b["flagged_turns"] == 0 and s["flagged_share"] == 0.0
    assert s["with_judges"] == {"turns": 4, "share": 1.0}
    assert b["with_judges"] is None
    t = judged["turns"][0]
    assert not t["flagged"] and t["flagged_with_judges"]
    assert set(t["judge_flagged_metrics"]) == {SPEAK, CONC}
    assert t["judge_flag_reasons"] and t["flag_reasons"] == []
    assert judged["worst_turns"] and set(judged["worst_turns"][0]["flagged_metrics"]) == {
        SPEAK,
        CONC,
    }
    assert base["worst_turns"] == []


def test_the_exit_decision_uses_the_share_without_judges_by_default():
    report = run_messages(MIXED, cfg("markup", SPEAK), client=ScriptedJudgeClient(rate(0)))
    s = report["summary"]
    assert s["with_judges"]["share"] == 1.0 and s["flagged_share"] == 0.0
    assert s["passed"] is True and s["decided_by"] == "without_judges"
    text = format_summary(report)
    assert "without judges" in text and "with judges" in text and text.rstrip().endswith("PASS")


def test_the_config_can_let_the_judges_decide():
    report = run_messages(
        MIXED,
        cfg("markup", SPEAK, judges_decide_exit=True),
        client=ScriptedJudgeClient(rate(0)),
    )
    s = report["summary"]
    assert s["decided_by"] == "with_judges" and s["passed"] is False
    assert "with judges" in s["fail_reasons"][0]
    assert s["flagged_share"] == 0.0  # the deterministic share is unchanged either way


def test_judges_decide_exit_without_judges_changes_nothing():
    report = run_messages(MIXED, cfg("markup", judges_decide_exit=True))
    assert report["summary"]["decided_by"] == "without_judges" and report["summary"]["passed"]


def test_unscored_judge_turns_cannot_flag():
    report = run_messages(MIXED, cfg("markup", SPEAK), client=ScriptedJudgeClient(lambda p: "no"))
    assert report["summary"]["with_judges"]["turns"] == 0


# --- wrong-takeaway verdicts do not leak into the deterministic share ---------------

QUESTION = "Does it apply to my plan?"
ANSWER = "Yes. It applies to annual plans. However, this does not apply to renewals."


def test_a_judged_cut_flags_with_judges_only():
    from fakes import FakeClient, verdict

    messages = log(("c", [(QUESTION, ANSWER)]))
    config = RunConfig(
        stop_lag_seconds=0,
        enabled=("interruption_robustness",),
        thresholds={"interruption_robustness": 0.95},
    )
    plain = run_messages(messages, config)
    judged = run_messages(messages, config, client=FakeClient(lambda p: verdict(True, "high")))
    t = judged["turns"][0]
    details = t["metrics"]["interruption_robustness"]["details"]
    assert (
        details["score_without_judge"]
        == plain["turns"][0]["metrics"]["interruption_robustness"]["score"]
    )
    assert t["metrics"]["interruption_robustness"]["score"] < details["score_without_judge"]
    # the deterministic flags are exactly those of the run without a judge
    for key in ("flagged", "flagged_metrics", "flag_reasons"):
        assert t[key] == plain["turns"][0][key]
    assert judged["summary"]["flagged_share"] == plain["summary"]["flagged_share"]
    assert judged["summary"]["with_judges"]["turns"] >= plain["summary"]["flagged_turns"]


def test_a_judge_never_lowers_the_with_judges_flags_below_the_deterministic_ones():
    from fakes import FakeClient, verdict

    messages = log(("c", [(QUESTION, ANSWER)]))
    config = RunConfig(stop_lag_seconds=0, enabled=("interruption_robustness",))
    for answer in (verdict(False), verdict(True, "low")):
        r = run_messages(messages, config, client=FakeClient(lambda p, a=answer: a))
        assert r["summary"]["with_judges"]["turns"] >= r["summary"]["flagged_turns"]


# --- report shape and the command line --------------------------------------------------------


def test_the_report_names_the_judges_and_stays_serialisable():
    report = run(one(), ScriptedJudgeClient(rate(3), model="m1"), CONC, SPEAK)
    j = report["judge"]
    assert j["model"] == "m1" and j["context_tokens"] == 4096 and "not validated" in j["notice"]
    assert set(j["conversation_judges"]) == {CONC, SPEAK}
    assert {"calls", "failure_reasons", "unscored_turns", "judged_turns"} <= set(
        j["conversation_judges"][CONC]
    )
    assert [m["kind"] for m in report["metrics"]] == ["rule", "judge", "judge"]
    json.dumps(report)
    text = format_summary(report)
    assert f"{CONC}: scored 1 of 1" in text and "model m1" in text


def _write(tmp_path, rows):
    path = tmp_path / "log.jsonl"
    path.write_text(
        "\n".join(
            json.dumps({"conversation_id": m.conversation_id, "role": m.role, "text": m.text})
            for m in rows
        )
        + "\n",
        encoding="utf-8",
    )
    return str(path)


def test_cli_without_judge_does_not_build_a_client(tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("a client was built")

    monkeypatch.setattr(cli, "make_client", boom)
    cli.main(["run", _write(tmp_path, one())])
    assert "conciseness_judge" not in capsys.readouterr().out


def test_cli_exit_code_ignores_judges_unless_configured(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "make_client", lambda c, allow_remote=False: ScriptedJudgeClient(rate(0))
    )
    log_path = _write(tmp_path, one())
    plain = tmp_path / "a.toml"
    plain.write_text('[metrics]\nenabled = ["markup", "speakability_judge"]\n', encoding="utf-8")
    assert cli.main(["run", log_path, "--config", str(plain), "--judge"]) == 0
    strict = tmp_path / "b.toml"
    strict.write_text(
        '[metrics]\nenabled = ["markup", "speakability_judge"]\n[run]\njudges_decide_exit = true\n',
        encoding="utf-8",
    )
    out = tmp_path / "r.json"
    assert cli.main(["run", log_path, "--config", str(strict), "--judge", "--out", str(out)]) == 1
    report = json.loads(out.read_text())
    assert report["summary"]["decided_by"] == "with_judges"
    assert report["config"]["run"]["judges_decide_exit"] is True
    capsys.readouterr()


def test_cli_judge_metric_in_the_config_without_the_flag_exits_2(tmp_path, capsys):
    cfg_path = tmp_path / "c.toml"
    cfg_path.write_text('[metrics]\nenabled = ["conciseness_judge"]\n', encoding="utf-8")
    assert cli.main(["run", _write(tmp_path, one()), "--config", str(cfg_path)]) == 2
    assert "--judge" in capsys.readouterr().err


# --- config -------------------------------------------------------------------------------------


def test_config_keys():
    c = parse_config(
        {
            "run": {"judges_decide_exit": True},
            "judge": {"max_turns": 50, "seed": 7},
            "llm": {"context_tokens": 16384},
        }
    )
    assert c.judges_decide_exit and c.judge_max_turns == 50 and c.judge_seed == 7
    assert c.llm.context_tokens == 16384
    d = c.as_dict()
    assert d["judge"] == {"max_turns": 50, "seed": 7} and d["llm"]["context_tokens"] == 16384
    default = parse_config({})
    assert default.judge_max_turns is None and default.judge_seed == scoring.DEFAULT_JUDGE_SEED
    assert default.judges_decide_exit is False and default.llm.context_tokens == 4096


@pytest.mark.parametrize(
    "data",
    [
        {"run": {"judges_decide_exit": "yes"}},
        {"judge": {"max_turns": 0}},
        {"judge": {"max_turns": 2.5}},
        {"judge": {"seed": -1}},
        {"judge": {"temperature": 0}},
        {"llm": {"context_tokens": 100}},
        {"llm": {"context_tokens": "big"}},
    ],
)
def test_bad_config_values(data):
    with pytest.raises(ConfigError):
        parse_config(data)


# --- through the real client (scripted transport) ---------------------------------------------


def real_client(tmp_path, responder, usage=None, **cfg):
    from speakability_eval.llm import LLMConfig, OpenAICompatClient

    sent = []

    def transport(request):
        body = json.loads(request.body)
        prompt = body["messages"][-1]["content"]
        sent.append(prompt)
        reply = {"choices": [{"message": {"content": responder(prompt)}}]}
        tokens = usage(body) if usage else len(prompt) // 4  # a plausible count
        if tokens is not None:
            reply["usage"] = {"prompt_tokens": tokens}
        return 200, json.dumps(reply)

    cfg.setdefault("cache_dir", str(tmp_path / "cache"))
    client = OpenAICompatClient(LLMConfig(**cfg), transport=transport, sleep=lambda s: None)
    return client, sent


def test_the_second_run_is_served_from_the_cache(tmp_path):
    client, sent = real_client(tmp_path, rate(3), context_tokens=8192)
    first = run_messages(one(), cfg(CONC, llm=client.config), client=client)
    assert len(sent) == 1 and first["judge"]["calls"] == 1
    again, sent2 = real_client(tmp_path, rate(1), context_tokens=8192)
    second = run_messages(one(), cfg(CONC, llm=again.config), client=again)
    assert sent2 == [] and second["judge"]["cache_hits"] == 1 and second["judge"]["calls"] == 0
    assert metric_of(second)["score"] == 1.0  # the cached rating, not the new responder's


def test_a_reply_cut_by_the_context_window_is_reported_and_not_cached(tmp_path):
    client, sent = real_client(tmp_path, rate(1), usage=lambda b: 4096, context_tokens=4096)
    report = run_messages(one(), cfg(CONC, llm=client.config), client=client)
    assert report["turns"][0]["judge_unscored"] == {CONC: "prompt_truncated"}
    assert report["judge"]["failure_reasons"] == {"prompt_truncated": 1}
    assert not list((tmp_path / "cache").rglob("*.json"))
    # the user raises the window on the server; the same request is asked again and scored
    fixed, sent2 = real_client(tmp_path, rate(3), usage=lambda b: 3500, context_tokens=16384)
    report = run_messages(one(), cfg(CONC, llm=fixed.config), client=fixed)
    assert len(sent2) == 1 and metric_of(report)["score"] == 1.0


def test_the_call_cap_leaves_later_conversations_unscored(tmp_path):
    client, sent = real_client(tmp_path, rate(1), max_calls=1)
    messages = log(("a", [("q", "x")]), ("b", [("q", "y")]), ("c", [("q", "z")]))
    report = run_messages(messages, cfg(SPEAK, llm=client.config), client=client)
    scored = [t["conversation_id"] for t in report["turns"] if SPEAK in t["metrics"]]
    assert scored == ["a"] and len(sent) == 1
    j = report["judge"]
    assert j["refused_over_cap"] == 2 and j["failure_reasons"] == {"over_cap": 2}
    assert "call cap reached" in format_summary(report)


def test_a_dead_endpoint_leaves_judge_turns_unscored_and_the_exit_code_alone(tmp_path):
    from speakability_eval.llm import LLMConfig, OpenAICompatClient

    def refuse(request):
        raise ConnectionRefusedError

    client = OpenAICompatClient(
        LLMConfig(cache_dir="", retries=0), transport=refuse, sleep=lambda s: None
    )
    report = run_messages(
        log(("a", [("q", "x")]), ("b", [("q", "y")])), cfg(CONC, SPEAK), client=client
    )
    assert report["summary"]["passed"] is True
    assert report["judge"]["failure_reasons"] == {"connection_error": 3, "endpoint_down": 1}
    assert all(set(t["judge_unscored"].values()) == {"call_failed"} for t in report["turns"])
