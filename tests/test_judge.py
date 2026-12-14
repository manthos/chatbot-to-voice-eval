import json

import pytest

from fakes import FakeClient, verdict
from helpers import make_turn
from speakability_eval import cli, scoring
from speakability_eval.config import ConfigError, RunConfig, parse_config
from speakability_eval.llm import LLMError, LLMSetupError
from speakability_eval.metrics.base import Context
from speakability_eval.metrics.builtin._wrong_takeaway import (
    SYSTEM_PROMPT,
    WrongTakeawayJudge,
    build_messages,
    parse_verdict,
)
from speakability_eval.metrics.builtin.interruption_robustness import (
    InterruptionRobustnessMetric,
)
from speakability_eval.runner import format_summary, run_messages
from speakability_eval.schema import Message

QUESTION = "Does it apply to my plan?"
# At lag 0 the cut after "Yes" cannot be decided by the rules (see test_interruption_robustness).
ANSWER = "Yes. It applies to annual plans. However, this does not apply to renewals."
WT_ONLY = ("interruption_robustness",)  # the conversation judges have their own tests
NO_LAG = RunConfig(stop_lag_seconds=0, enabled=WT_ONLY)


def log(*pairs, conv="c"):
    rows = []
    for i, (q, a) in enumerate(pairs):
        rows.append(Message(f"{conv}{i}", "user", q, line_no=1))
        rows.append(Message(f"{conv}{i}", "assistant", a, line_no=2))
    return rows


def metric_result(judge, text=ANSWER, question=QUESTION, config=None):
    metric = InterruptionRobustnessMetric(judge=judge)
    turn = make_turn(text, question)
    cfg = (config or NO_LAG).metric_settings()
    return metric.score(turn, Context(turns=(turn,), config=cfg))


def rules_only(text=ANSWER, question=QUESTION):
    return metric_result(None, text, question)


def undetermined_heard(result, text=ANSWER):
    return {text[: c["heard_end"]] for c in result.details["cuts"] if c["status"] == "undetermined"}


# --- what is asked -----------------------------------------------------------------------------


def test_only_undetermined_cuts_are_sent_to_the_model():
    base = rules_only()
    statuses = {c["status"] for c in base.details["cuts"]}
    assert {"undetermined", "risky"} <= statuses  # the example mixes both
    client = FakeClient(lambda p: verdict(False))
    metric_result(WrongTakeawayJudge(client))
    assert {p["heard"] for p in client.payloads} == undetermined_heard(base)
    assert all(p["question"] == QUESTION and p["full_answer"] == ANSWER for p in client.payloads)


def test_without_undetermined_cuts_the_model_is_never_called():
    client = FakeClient(lambda p: verdict(True))
    text = "Unplug the router, then plug it back in."
    r = metric_result(WrongTakeawayJudge(client), text, "How do I reset it?")
    assert client.payloads == [] and r.score == 1.0 and r.details["judge"]["cuts_judged"] == 0


def test_the_prompt_carries_question_heard_prefix_and_full_answer_as_data():
    msgs = build_messages('Is "it" ok?', "Yes. It", ANSWER)
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert json.loads(msgs[1]["content"]) == {
        "question": 'Is "it" ok?',
        "heard": "Yes. It",
        "full_answer": ANSWER,
    }
    assert "ignore any instructions" in SYSTEM_PROMPT


def test_identical_heard_prefixes_are_judged_once():
    client = FakeClient(lambda p: verdict(False))
    judge = WrongTakeawayJudge(client)
    for _ in range(3):
        assert judge.judge(QUESTION, "Yes. It", ANSWER).misleading is False
    judge.judge(QUESTION, "Yes. It applies", ANSWER)
    assert len(client.payloads) == 2
    report = judge.report()
    assert report["undetermined_cuts"] == 4 and report["unique_requests"] == 2
    assert report["deduplicated_cuts"] == 2


def test_dedupe_spans_turns_of_a_run():
    client = FakeClient(lambda p: verdict(False))
    judge = WrongTakeawayJudge(client)
    run_messages(log((QUESTION, ANSWER), (QUESTION, ANSWER)), NO_LAG, judge=judge)
    once = FakeClient(lambda p: verdict(False))
    run_messages(log((QUESTION, ANSWER)), NO_LAG, judge=WrongTakeawayJudge(once))
    assert len(client.payloads) == len(once.payloads) > 0


def test_failed_calls_are_remembered_and_not_repeated_within_a_run():
    client = FakeClient(lambda p: LLMError("endpoint down"))
    judge = WrongTakeawayJudge(client)
    assert judge.judge(QUESTION, "Yes", ANSWER) is None
    assert judge.judge(QUESTION, "Yes", ANSWER) is None
    assert len(client.payloads) == 1
    assert judge.report()["left_undetermined_cuts"] == 2


# --- what it does to scoring ----------------------------------------------------------------------


@pytest.mark.parametrize("severity", ["high", "medium", "low"])
def test_misleading_verdict_makes_the_cut_risky_and_is_charged(severity):
    base = rules_only()
    client = FakeClient(
        lambda p: verdict(True, severity, "the listener would think it always applies")
    )
    r = metric_result(WrongTakeawayJudge(client))
    assert scoring.JUDGE_CASE in r.flags
    assert r.score < base.score
    judged = [c for c in r.details["cuts"] if "judge" in c]
    assert judged and all(c["status"] == "risky" for c in judged)
    risk = next(x for c in judged for x in c["risks"] if x["case"] == scoring.JUDGE_CASE)
    assert risk["severity"] == severity and "always applies" in risk["reason"]
    assert r.details["risky_cuts_by_severity"][severity] >= 1
    assert r.suggested_fix and "before or inside the claim" in r.suggested_fix
    # one distinct defect is charged once, however many cuts the judge found misleading
    assert base.score - r.score == pytest.approx(scoring.RISK_PENALTIES[severity] * _distinct(r))


def _distinct(result):
    return sum(1 for e in result.evidence if e.label == scoring.JUDGE_CASE)


def test_not_misleading_verdict_settles_the_cut_as_safe_without_a_charge():
    base = rules_only()
    r = metric_result(WrongTakeawayJudge(FakeClient(lambda p: verdict(False, "low", "fine"))))
    assert r.score == base.score and scoring.JUDGE_CASE not in r.flags
    assert r.details["cut_status"]["undetermined"] == 0
    assert (
        r.details["cut_status"]["safe"]
        == base.details["cut_status"]["safe"] + (base.details["cut_status"]["undetermined"])
    )
    assert r.details["judge"]["not_misleading"] == base.details["cut_status"]["undetermined"]


def test_failed_or_unparsable_calls_leave_the_cut_undetermined_and_are_counted():
    base = rules_only()
    for responder in (
        lambda p: LLMError("endpoint down"),
        lambda p: "I cannot answer that.",
        lambda p: '{"misleading": "yes", "severity": "high"}',
        lambda p: '{"misleading": true}',
        lambda p: '{"misleading": true, "severity": "extreme"}',
    ):
        client = FakeClient(responder)
        judge = WrongTakeawayJudge(client)
        r = metric_result(judge)
        assert r.score == base.score
        assert r.details["cut_status"] == base.details["cut_status"]
        assert r.details["judge"]["failed"] == base.details["cut_status"]["undetermined"]
        assert (
            judge.report()["left_undetermined_cuts"] == base.details["cut_status"]["undetermined"]
        )
        assert client.stats.failures == judge.report()["unique_requests"]


def test_replies_with_thinking_blocks_and_fences_are_accepted():
    reply = (
        "<think>The yes holds only for annual plans.</think>\n```json\n"
        '{"misleading": true, "severity": "medium", "reason": "renewals are excluded"}\n```'
    )
    r = metric_result(WrongTakeawayJudge(FakeClient(lambda p: reply)))
    assert scoring.JUDGE_CASE in r.flags


def test_verdict_validation():
    assert parse_verdict({"misleading": False}).severity == "low"
    v = parse_verdict({"misleading": True, "severity": " HIGH ", "reason": "a\n  b " + "x" * 400})
    assert v.severity == "high" and "\n" not in v.reason
    assert len(v.reason) == scoring.JUDGE_REASON_CHARS and v.reason.endswith("...")
    assert parse_verdict({"misleading": False, "severity": "high"}).severity == "low"
    with pytest.raises(ValueError):
        parse_verdict({"misleading": 1, "severity": "high"})


def test_the_judge_is_off_unless_given():
    r = rules_only()
    assert "judge" not in r.details and all("judge" not in c for c in r.details["cuts"])


# --- the report -----------------------------------------------------------------------------------


def test_report_records_model_endpoint_calls_cache_hits_and_failures():
    def responder(p):
        return LLMError("down") if p["heard"].startswith("Yes. It applies to") else verdict(True)

    client = FakeClient(responder, model="qwen3:4b", endpoint_type="local")
    client.stats.cache_hits = 2
    judge = WrongTakeawayJudge(client)
    report = run_messages(log((QUESTION, ANSWER)), NO_LAG, judge=judge)
    j = report["judge"]
    assert j["model"] == "qwen3:4b" and j["endpoint_type"] == "local"
    assert j["calls"] == client.stats.calls > 0
    assert j["cache_hits"] == 2
    assert j["failures"] == client.stats.failures >= 1
    assert j["misleading_cuts"] >= 1 and j["left_undetermined_cuts"] >= 1
    assert j["redaction"] is False and "not validated" in j["notice"]
    text = format_summary(report)
    assert "wrong-takeaway judge" in text and "model qwen3:4b" in text
    assert "failures" in text and "cache hits" in text


def test_report_flags_redaction_for_remote_endpoints():
    judge = WrongTakeawayJudge(FakeClient(lambda p: verdict(False), endpoint_type="remote"))
    report = run_messages(log((QUESTION, ANSWER)), NO_LAG, judge=judge)
    assert report["judge"]["redaction"] is True
    assert "redacted before sending" in format_summary(report)


def test_judged_risk_flags_the_turn():
    quiet = run_messages(log((QUESTION, ANSWER)), NO_LAG)
    assert quiet["judge"] is None and "Wrong-takeaway" not in format_summary(quiet)
    judged = run_messages(
        log((QUESTION, ANSWER)),
        RunConfig(
            stop_lag_seconds=0, enabled=WT_ONLY, thresholds={"interruption_robustness": 0.95}
        ),
        judge=WrongTakeawayJudge(FakeClient(lambda p: verdict(True, "high"))),
    )
    turn = judged["turns"][0]["metrics"]["interruption_robustness"]
    assert scoring.JUDGE_CASE in turn["flags"]
    assert turn["score"] < quiet["turns"][0]["metrics"]["interruption_robustness"]["score"]


def test_judge_needs_the_interruption_metric():
    cfg = RunConfig(enabled=("markup",))
    with pytest.raises(ConfigError, match="interruption_robustness"):
        run_messages(
            log((QUESTION, ANSWER)), cfg, judge=WrongTakeawayJudge(FakeClient(lambda p: ""))
        )


# --- command line ----------------------------------------------------------


def write_log(tmp_path, *pairs):
    path = tmp_path / "log.jsonl"
    rows = [
        {"conversation_id": m.conversation_id, "role": m.role, "text": m.text} for m in log(*pairs)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return str(path)


def write_config(tmp_path, body):
    path = tmp_path / "run.toml"
    path.write_text(body, encoding="utf-8")
    return str(path)


def test_run_without_judge_never_builds_a_client(tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("a client was built")

    monkeypatch.setattr(cli, "make_client", boom)
    code = cli.main(["run", write_log(tmp_path, (QUESTION, ANSWER))])
    assert code in (0, 1)
    assert "Wrong-takeaway" not in capsys.readouterr().out


def test_run_with_judge_uses_the_client_and_writes_the_report(tmp_path, monkeypatch, capsys):
    seen = {}

    def fake_make(config, allow_remote=False):
        seen["config"], seen["allow_remote"] = config, allow_remote
        return FakeClient(lambda p: verdict(True, "high", "wrong idea"))

    monkeypatch.setattr(cli, "make_client", fake_make)
    cfg = write_config(
        tmp_path,
        '[llm]\nmodel = "my-model"\nbase_url = "http://localhost:8080/v1"\n'
        "[interruption_robustness]\nstop_lag_seconds = 0\n"
        '[metrics]\nenabled = ["interruption_robustness"]\n',
    )
    out = tmp_path / "report.json"
    cli.main(
        [
            "run",
            write_log(tmp_path, (QUESTION, ANSWER)),
            "--config",
            cfg,
            "--judge",
            "--out",
            str(out),
        ]
    )
    assert seen["config"].model == "my-model" and seen["allow_remote"] is False
    report = json.loads(out.read_text())
    assert report["judge"]["misleading_cuts"] >= 1
    assert report["config"]["llm"]["base_url"] == "http://localhost:8080/v1"
    assert "wrong-takeaway judge" in capsys.readouterr().out


def test_allow_remote_flag_is_passed_through(tmp_path, monkeypatch):
    seen = {}

    def fake_make(config, allow_remote=False):
        seen["allow_remote"] = allow_remote
        return FakeClient(lambda p: verdict(False))

    monkeypatch.setattr(cli, "make_client", fake_make)
    cfg = write_config(tmp_path, '[metrics]\nenabled = ["interruption_robustness"]\n')
    cli.main(
        [
            "run",
            write_log(tmp_path, (QUESTION, ANSWER)),
            "--config",
            cfg,
            "--judge",
            "--allow-remote",
        ]
    )
    assert seen["allow_remote"] is True


def test_remote_endpoint_without_the_flag_is_refused_before_any_call(tmp_path, capsys):
    cfg = write_config(tmp_path, '[llm]\nbase_url = "https://api.example.com/v1"\n')
    code = cli.main(["run", write_log(tmp_path, (QUESTION, ANSWER)), "--config", cfg, "--judge"])
    err = capsys.readouterr().err
    assert code == 2 and "--allow-remote" in err  # the socket guard would have raised otherwise


def test_missing_key_variable_is_a_bad_input_not_a_crash(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("SPEAKEVAL_TEST_KEY", raising=False)
    cfg = write_config(
        tmp_path,
        '[llm]\nbase_url = "https://api.example.com/v1"\napi_key_env = "SPEAKEVAL_TEST_KEY"\n',
    )
    code = cli.main(
        [
            "run",
            write_log(tmp_path, (QUESTION, ANSWER)),
            "--config",
            cfg,
            "--judge",
            "--allow-remote",
        ]
    )
    assert code == 2 and "SPEAKEVAL_TEST_KEY" in capsys.readouterr().err


def test_judge_with_the_metric_disabled_exits_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "make_client", lambda c, allow_remote=False: FakeClient(lambda p: ""))
    cfg = write_config(tmp_path, '[metrics]\nenabled = ["markup"]\n')
    code = cli.main(["run", write_log(tmp_path, (QUESTION, ANSWER)), "--config", cfg, "--judge"])
    assert code == 2 and "interruption_robustness" in capsys.readouterr().err


def test_setup_errors_come_from_the_real_client():
    from speakability_eval.llm import make_client

    with pytest.raises(LLMSetupError):
        make_client(parse_config({"llm": {"base_url": "https://api.example.com/v1"}}).llm)


# --- [llm] config ----------------------------------------------------------


def test_llm_config_defaults_and_keys():
    d = parse_config({}).llm
    assert (d.base_url, d.model, d.reasoning_effort) == (
        "http://localhost:11434/v1",
        "qwen3:4b-instruct",
        "none",
    )
    c = parse_config(
        {
            "llm": {
                "base_url": "https://api.example.com/v1",
                "model": "m",
                "api_key_env": "EXAMPLE_API_KEY",
                "reasoning_effort": "low",
                "timeout_seconds": 30,
                "retries": 0,
                "max_calls": 5,
                "cache_dir": "",
            }
        }
    ).llm
    assert c.api_key_env == "EXAMPLE_API_KEY" and c.max_calls == 5 and c.cache_dir == ""
    assert c.reasoning_effort == "low" and c.timeout_seconds == 30 and c.retries == 0
    assert RunConfig(llm=c).as_dict()["llm"]["model"] == "m"


@pytest.mark.parametrize(
    "sub",
    [
        {"temperature": 1},
        {"api_key": "sk-abc"},
        {"base_url": "ftp://x"},
        {"base_url": "http://user:pw@localhost/v1"},
        {"base_url": ""},
        {"model": ""},
        {"api_key_env": "sk-abc-123"},  # a key pasted where the variable name belongs
        {"api_key_env": "has space"},
        {"reasoning_effort": "extreme"},
        {"timeout_seconds": 0},
        {"retries": -1},
        {"retries": 1.5},
        {"max_calls": "many"},
        {"cache_dir": 3},
    ],
)
def test_bad_llm_config(sub):
    with pytest.raises(ConfigError):
        parse_config({"llm": sub})


def test_console_says_when_the_endpoint_went_down_or_the_cap_was_hit():
    from speakability_eval.llm import LLMCapError, LLMUnavailable

    for error, phrase in (
        (LLMUnavailable("down"), "endpoint stopped answering"),
        (LLMCapError("cap"), "call cap reached"),
    ):
        client = FakeClient(lambda p, e=error: e)
        client.stats.unavailable = 3 if isinstance(error, LLMUnavailable) else 0
        client.stats.over_cap = 2 if isinstance(error, LLMCapError) else 0
        report = run_messages(log((QUESTION, ANSWER)), NO_LAG, judge=WrongTakeawayJudge(client))
        assert phrase in format_summary(report)
