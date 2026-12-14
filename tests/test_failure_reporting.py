"""Failed calls are reported by reason in `run` and `compare`, with a hint when they timed out;
the timeout is configurable. Fakes only, no network."""

import pytest

from fakes import CompareFake, ScriptedJudgeClient, fact_check
from speakability_eval import scoring
from speakability_eval.compare import compare_messages, format_comparison
from speakability_eval.config import ConfigError, RunConfig, parse_config
from speakability_eval.llm import LLMConfig, LLMError, client_report
from speakability_eval.runner import format_summary, run_messages
from speakability_eval.schema import Message

CONC, SPEAK = "conciseness_judge", "speakability_judge"


def log(answer):
    return [Message("c", "user", "How?", line_no=1), Message("c", "assistant", answer, line_no=2)]


class Timing(ScriptedJudgeClient):
    """A scripted client that has a config, as the real one does."""

    def __init__(self, responder, config):
        super().__init__(responder)
        self.config = config


def test_the_timeout_is_a_config_key_and_unset_means_the_endpoint_default():
    cfg = parse_config({"llm": {"timeout_seconds": 600}})
    assert cfg.llm.timeout_seconds == 600 and cfg.llm.effective_timeout() == 600
    assert parse_config({"llm": {}}).llm.timeout_seconds is None
    assert RunConfig().llm.effective_timeout() == scoring.DEFAULT_LLM_TIMEOUT_LOCAL_SECONDS
    with pytest.raises(ConfigError):
        parse_config({"llm": {"timeout_seconds": 0}})


def test_the_client_report_carries_the_timeout_in_use():
    client = Timing(lambda p: "[]", LLMConfig(timeout_seconds=42))
    assert client_report(client)["timeout_seconds"] == 42
    assert client_report(Timing(lambda p: "[]", LLMConfig()))["timeout_seconds"] == 300
    assert client_report(ScriptedJudgeClient(lambda p: "[]"))["timeout_seconds"] is None


def test_run_says_how_many_calls_timed_out_and_what_to_change():
    client = Timing(lambda p: LLMError("slow", "timeout"), LLMConfig(timeout_seconds=7))
    cfg = RunConfig(enabled=("markup", CONC))
    report = run_messages(log("Plain answer."), cfg, client=client)
    text = format_summary(report)
    assert "failures 1 (timeout 1)" in text
    assert "1 call(s) timed out after 7 s" in text and "llm.timeout_seconds" in text


def test_run_prints_other_reasons_without_the_timeout_hint():
    client = Timing(lambda p: LLMError("HTTP 500", "http_500"), LLMConfig())
    report = run_messages(log("Plain."), RunConfig(enabled=("markup", CONC)), client=client)
    text = format_summary(report)
    assert "failures 1 (http_500 1)" in text and "timed out" not in text


def test_compare_prints_failed_calls_by_reason_for_each_log_and_the_fact_check():
    def make():
        return CompareFake(
            judge=lambda p: LLMError("slow", "timeout"),
            guard=lambda p: LLMError("down", "connection_error"),
        )

    clients = []

    def factory():
        c = make()
        c.config = LLMConfig(timeout_seconds=9)
        clients.append(c)
        return c

    cfg = RunConfig(enabled=("markup", SPEAK))
    r = compare_messages(log("Do it now."), log("Do it later."), cfg, client_factory=factory)
    text = format_comparison(r)
    assert "before: model fake-model" in text and "(timeout 1)" in text
    assert "fact check: model fake-model" in text and "(connection_error 1)" in text
    assert "timed out after 9 s" in text and "llm.timeout_seconds" in text
    assert r["judge"]["before"]["failure_reasons"] == {"timeout": 1}
    assert r["judge"]["correctness_guard"]["failure_reasons"] == {"connection_error": 1}
    assert "findings kept 0" in text


def test_compare_without_failures_prints_no_reasons_or_hint():
    def factory():
        return CompareFake(
            judge=lambda p: '[{"turn_id": 0, "rating": 1}]', guard=lambda p: fact_check()
        )

    cfg = RunConfig(enabled=("markup", SPEAK))
    r = compare_messages(log("Do it now."), log("Do it later."), cfg, client_factory=factory)
    text = format_comparison(r)
    assert "failures 0" in text and "timed out" not in text
