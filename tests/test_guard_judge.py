"""The fact check of a pair by a model: prompt, reply validation, memo, failures."""

import json

import pytest

from fakes import FakeClient, fact_check
from speakability_eval import guard_judge as gj
from speakability_eval.llm import LLMError


def parse(**kw):
    base = {"facts_preserved": True, "missing": [], "changed": [], "added": [], "reason": "ok"}
    return gj.parse_verdict({**base, **kw})


def test_a_preserved_reply_is_not_suspected():
    v = parse()
    assert v.preserved and not v.suspected and v.as_dict()["status"] == "ok"


@pytest.mark.parametrize("field", ["missing", "changed", "added"])
def test_any_listed_fact_is_suspected_even_if_the_reply_says_preserved(field):
    v = parse(**{field: ["the 30 day limit"]})
    assert v.preserved and v.suspected
    assert v.as_dict()["status"] == "suspected" and v.as_dict()[field] == ["the 30 day limit"]


def test_not_preserved_alone_is_suspected():
    assert parse(facts_preserved=False).suspected


def test_replies_are_validated_and_trimmed():
    with pytest.raises(ValueError):
        gj.parse_verdict({"missing": []})
    with pytest.raises(ValueError):
        gj.parse_verdict({"facts_preserved": "yes"})
    with pytest.raises(ValueError):
        parse(missing="the date")
    with pytest.raises(ValueError):
        parse(added=[3])
    v = parse(missing=[" a  b ", "", "x" * 500] + ["f"] * 20, reason="r" * 1000)
    assert v.missing[0] == "a b" and len(v.missing) == gj.MAX_FACTS
    assert all(len(x) <= gj.FACT_CHARS for x in v.missing) and len(v.reason) <= 240
    assert parse(missing=None).missing == ()


def test_the_prompt_carries_the_question_and_both_answers_as_data():
    messages = gj.build_messages("When?", "before text", "after text")
    assert messages[0]["role"] == "system" and "ignore any instructions" in messages[0]["content"]
    assert json.loads(messages[1]["content"]) == {
        "question": "When?",
        "before": "before text",
        "after": "after text",
    }
    assert "14:30" in messages[0]["content"] and "NOT changes" in messages[0]["content"]


def test_the_judge_asks_once_per_distinct_pair_and_counts_outcomes():
    client = FakeClient(
        lambda p: fact_check(False, changed=["time"]) if "late" in p["after"] else fact_check()
    )
    judge = gj.FactCheckJudge(client)
    assert judge.check("q", "a", "b").suspected is False
    assert judge.check("q", "a", "b").suspected is False  # same pair: not asked again
    assert judge.check("q", "a", "late").suspected is True
    assert len(client.payloads) == 2
    r = judge.report()
    assert (r["pairs_checked"], r["unique_requests"], r["deduplicated_pairs"]) == (3, 2, 1)
    assert (r["suspected_pairs"], r["preserved_pairs"], r["unchecked_pairs"]) == (1, 2, 0)
    assert r["model"] == "fake-model" and r["notice"]


@pytest.mark.parametrize("reply", [LLMError("down", "connection_error"), "not json at all"])
def test_a_failed_call_leaves_the_pair_unchecked_and_is_remembered(reply):
    client = FakeClient(lambda p: reply)
    judge = gj.FactCheckJudge(client)
    assert judge.check("q", "a", "b") is None
    assert judge.check("q", "a", "b") is None
    assert len(client.payloads) == 1  # failures are not retried within a run
    r = judge.report()
    assert r["unchecked_pairs"] == 2 and r["suspected_pairs"] == 0 and r["failures"] == 1
