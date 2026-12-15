"""replay: answers from a fake model, resumable, with a fingerprint of the settings.
The demo scenario in examples/support is checked here too. No network."""

import json
from pathlib import Path

import pytest

from fakes import AnswerFake
from speakability_eval import answers
from speakability_eval.answers import (
    Question,
    QuestionError,
    ReplayError,
    compose_system,
    fingerprint,
    parse_questions,
    replay,
)
from speakability_eval.cli import main
from speakability_eval.llm import LLMCapError, LLMConfig, LLMError, LLMUnavailable, redact
from speakability_eval.schema import group_conversations, load_log

SUPPORT = Path(__file__).parents[1] / "examples" / "support"
CTX = 4096


def qs(*pairs):
    return [Question(cid, tuple(msgs)) for cid, msgs in pairs]


def echo(messages):
    return "Answer to: " + messages[-1]["content"]


def run(questions, client, out, system="SYS", fp="fp1"):
    seen = []
    result = replay(
        questions,
        system,
        client,
        out,
        config_fingerprint=fp,
        context_tokens=CTX,
        progress=seen.append,
    )
    return result, seen


# --- the system message and the questions file --------------------------------------------------


def test_system_message_is_system_then_knowledge_then_addendum_and_nothing_else():
    msg = compose_system("You help.\n", "Fact one.\n", "- Say it plainly.\n- Short.\n")
    assert msg == (
        "You help.\n\n"
        f"{answers.KNOWLEDGE_HEADING}\nFact one.\n\n"
        f"{answers.ADDENDUM_HEADING}\n- Say it plainly.\n- Short."
    )
    assert compose_system("You help.", "Fact one.") == compose_system(
        "You help.", "Fact one.", " \n"
    )
    assert compose_system("S", "K").startswith("S\n\nKnowledge base:")
    # the part shared by the runs with and without an addendum comes first and is identical
    assert compose_system("S", "K", "- x").startswith(compose_system("S", "K"))


def test_parse_questions_reads_the_export_replay_format():
    rows = parse_questions(
        [
            '{"conversation_id": "a", "user_messages": ["one", "two"]}',
            "",
            '{"conversation_id": "b", "user_messages": ["x"]}',
        ]
    )
    assert rows == qs(("a", ["one", "two"]), ("b", ["x"]))


@pytest.mark.parametrize(
    "line, message",
    [
        ("nope", "line 1: invalid JSON"),
        ("[]", "line 1: each line must be a JSON object"),
        ('{"conversation_id": "a"}', "missing field(s): user_messages"),
        ('{"conversation_id": "a", "user_messages": ["x"], "extra": 1}', "unknown field(s): extra"),
        (
            '{"conversation_id": " ", "user_messages": ["x"]}',
            "'conversation_id' must be a non-empty",
        ),
        ('{"conversation_id": "a", "user_messages": []}', "non-empty list"),
        ('{"conversation_id": "a", "user_messages": [3]}', "user_messages[0] must be a string"),
        ('{"conversation_id": "a", "user_messages": [""]}', "cannot be replayed"),
    ],
)
def test_bad_question_lines_are_named_by_line(line, message):
    with pytest.raises(QuestionError) as err:
        parse_questions([line])
    assert message in str(err.value)


def test_duplicate_ids_and_an_empty_file_are_errors():
    row = '{"conversation_id": "a", "user_messages": ["x"]}'
    with pytest.raises(QuestionError, match="line 2: conversation_id 'a' appears twice"):
        parse_questions([row, row])
    with pytest.raises(QuestionError, match="no questions"):
        parse_questions(["", "  "])


# --- replay ---------------------------------------------------------------------------------------


def test_writes_a_canonical_log_in_question_order(tmp_path):
    out = tmp_path / "answers.jsonl"
    client = AnswerFake(echo)
    result, seen = run(qs(("a", ["first"]), ("b", ["second"])), client, out)
    assert result.complete and result.answered == 2 and result.skipped == 0
    messages = load_log(out)  # the schema validates it
    assert [(m.conversation_id, m.role, m.text) for m in messages] == [
        ("a", "user", "first"),
        ("a", "assistant", "Answer to: first"),
        ("b", "user", "second"),
        ("b", "assistant", "Answer to: second"),
    ]
    assert seen == ["[1/2] a: answered", "[2/2] b: answered"]
    meta = json.loads(Path(str(out) + ".meta.json").read_text(encoding="utf-8"))
    assert meta["model"] == "fake-answerer" and meta["fingerprint"] == "fp1"


def test_every_call_carries_the_system_message_and_the_history_of_the_conversation(tmp_path):
    client = AnswerFake(echo)
    run(qs(("a", ["one", "two"])), client, tmp_path / "o.jsonl", system="THE SYSTEM")
    first, second = client.calls
    assert first == [
        {"role": "system", "content": "THE SYSTEM"},
        {"role": "user", "content": "one"},
    ]
    assert second == [
        {"role": "system", "content": "THE SYSTEM"},
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "Answer to: one"},
        {"role": "user", "content": "two"},
    ]
    assert [m.text for m in load_log(tmp_path / "o.jsonl")] == [
        "one",
        "Answer to: one",
        "two",
        "Answer to: two",
    ]


def test_progress_marks_cached_answers(tmp_path):
    client = AnswerFake(echo, cached=lambda m: True)
    _, seen = run(qs(("a", ["x"])), client, tmp_path / "o.jsonl")
    assert seen == ["[1/1] a: answered (from cache)"]


def test_a_failed_conversation_is_left_out_and_the_run_goes_on(tmp_path):
    def responder(messages):
        if messages[-1]["content"] == "bad":
            return LLMError("HTTP 500", "http_500")
        return "fine"

    out = tmp_path / "o.jsonl"
    client = AnswerFake(responder)
    result, seen = run(qs(("a", ["ok"]), ("b", ["bad"]), ("c", ["ok2"])), client, out)
    assert not result.complete and result.failed == {"b": "http_500"} and result.answered == 2
    assert list(group_conversations(load_log(out))) == ["a", "c"]
    assert "[2/3] b: FAILED (http_500)" in seen


def test_a_conversation_with_a_failed_later_turn_is_not_half_written(tmp_path):
    def responder(messages):
        return LLMError("slow", "timeout") if len(messages) > 2 else "first answer"

    out = tmp_path / "o.jsonl"
    result, _ = run(qs(("a", ["one", "two"])), AnswerFake(responder), out)
    assert result.failed == {"a": "timeout"}
    assert out.read_text(encoding="utf-8") == ""


@pytest.mark.parametrize(
    "error, reason", [(LLMCapError("cap"), "over_cap"), (LLMUnavailable("down"), "endpoint_down")]
)
def test_a_spent_cap_or_a_dead_endpoint_ends_the_run(tmp_path, error, reason):
    calls = []

    def responder(messages):
        calls.append(messages)
        return error if len(calls) == 2 else "fine"

    out = tmp_path / "o.jsonl"
    client = AnswerFake(responder)
    result, _ = run(qs(("a", ["1"]), ("b", ["2"]), ("c", ["3"]), ("d", ["4"])), client, out)
    assert result.stopped == reason and result.answered == 1
    assert result.failed == {"b": reason} and result.not_attempted == 2
    assert len(calls) == 2  # nothing was asked after the stop
    text = answers.format_result(result, client, out)
    assert "not attempted 2" in text and "run the same command again" in text


def test_a_second_run_answers_only_what_is_missing(tmp_path):
    out = tmp_path / "o.jsonl"
    questions = qs(("a", ["1"]), ("b", ["2"]), ("c", ["3"]))
    flaky = AnswerFake(lambda m: LLMError("x", "timeout") if m[-1]["content"] == "2" else "yes")
    first, _ = run(questions, flaky, out)
    assert first.failed == {"b": "timeout"}
    healthy = AnswerFake(lambda m: "later")
    second, seen = run(questions, healthy, out)
    assert second.complete and second.answered == 1 and second.skipped == 2
    assert len(healthy.calls) == 1 and healthy.calls[0][-1]["content"] == "2"
    assert "[1/3] a: already answered" in seen
    texts = {m.conversation_id: m.text for m in load_log(out) if m.role == "assistant"}
    assert texts == {"a": "yes", "b": "later", "c": "yes"}  # order of the file is the order run


def test_a_finished_output_is_not_asked_again(tmp_path):
    out = tmp_path / "o.jsonl"
    questions = qs(("a", ["1"]))
    run(questions, AnswerFake(echo), out)
    client = AnswerFake(echo)
    result, _ = run(questions, client, out)
    assert result.complete and result.skipped == 1 and client.calls == []


def test_resuming_with_other_settings_is_refused(tmp_path):
    out = tmp_path / "o.jsonl"
    questions = qs(("a", ["1"]), ("b", ["2"]))
    run(questions[:1], AnswerFake(echo), out, fp="one")
    with pytest.raises(ReplayError, match="other settings"):
        run(questions, AnswerFake(echo), out, fp="two")


def test_an_output_without_a_settings_file_is_refused(tmp_path):
    out = tmp_path / "o.jsonl"
    out.write_text(
        '{"conversation_id": "a", "role": "user", "text": "1"}\n'
        '{"conversation_id": "a", "role": "assistant", "text": "x"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ReplayError, match="other settings"):
        run(qs(("a", ["1"])), AnswerFake(echo), out)


def test_resuming_with_changed_questions_is_refused(tmp_path):
    out = tmp_path / "o.jsonl"
    run(qs(("a", ["1"])), AnswerFake(echo), out)
    with pytest.raises(ReplayError, match="does not match its questions"):
        run(qs(("a", ["changed"])), AnswerFake(echo), out)
    with pytest.raises(ReplayError, match="not in the questions"):
        run(qs(("z", ["1"])), AnswerFake(echo), out)


def test_a_damaged_output_is_refused_not_overwritten(tmp_path):
    out = tmp_path / "o.jsonl"
    run(qs(("a", ["1"])), AnswerFake(echo), out)
    with open(out, "a", encoding="utf-8") as fh:
        fh.write('{"conversation_id": "b", "role"')
    with pytest.raises(ReplayError, match="line 3"):
        run(qs(("a", ["1"]), ("b", ["2"])), AnswerFake(echo), out)


def test_the_fingerprint_follows_model_endpoint_effort_and_system_message():
    base = fingerprint(LLMConfig(), "s")
    assert base == fingerprint(LLMConfig(), "s")
    assert base != fingerprint(LLMConfig(model="other"), "s")
    assert base != fingerprint(LLMConfig(base_url="http://localhost:8000/v1"), "s")
    assert base != fingerprint(LLMConfig(reasoning_effort="low"), "s")
    assert base != fingerprint(LLMConfig(), "s2")
    # the retry count, the cap and the cache directory do not change the answers
    assert base == fingerprint(LLMConfig(retries=5, max_calls=9, cache_dir=""), "s")


def test_the_prompt_check_is_passed_to_the_client(tmp_path):
    huge = AnswerFake(echo)
    result, _ = run(qs(("a", ["x" * 20000])), huge, tmp_path / "o.jsonl")
    assert result.failed == {"a": "prompt_truncated"}


# --- the command ---------------------------------------------------------------------------------


@pytest.fixture
def files(tmp_path):
    (tmp_path / "system.txt").write_text("You help customers.", encoding="utf-8")
    (tmp_path / "knowledge.txt").write_text("The shop opens at 9.", encoding="utf-8")
    (tmp_path / "addendum.txt").write_text("- Say it plainly.\n", encoding="utf-8")
    (tmp_path / "q.jsonl").write_text(
        '{"conversation_id": "a", "user_messages": ["When do you open?"]}\n', encoding="utf-8"
    )
    return tmp_path


def command(files, *extra):
    return [
        "replay",
        str(files / "q.jsonl"),
        "--system",
        str(files / "system.txt"),
        "--knowledge",
        str(files / "knowledge.txt"),
        "--out",
        str(files / "answers.jsonl"),
        *extra,
    ]


@pytest.fixture
def fake_client(monkeypatch):
    holder = {}

    def make(config, allow_remote=False):
        holder["config"], holder["allow_remote"] = config, allow_remote
        holder["client"] = AnswerFake(echo, model=config.model)
        return holder["client"]

    monkeypatch.setattr("speakability_eval.cli.make_client", make)
    return holder


def test_cli_replays_and_prints_progress_to_stderr(files, fake_client, capsys):
    assert main(command(files)) == 0
    captured = capsys.readouterr()
    assert "[1/1] a: answered" in captured.err
    assert "All questions are answered." in captured.out and "model" in captured.out
    system = fake_client["client"].calls[0][0]["content"]
    assert system == "You help customers.\n\nKnowledge base:\nThe shop opens at 9."
    assert main(["validate", str(files / "answers.jsonl")]) == 0


def test_cli_puts_the_addendum_file_into_the_system_message(files, fake_client):
    assert main(command(files, "--addendum", str(files / "addendum.txt"))) == 0
    system = fake_client["client"].calls[0][0]["content"]
    assert system.endswith(f"{answers.ADDENDUM_HEADING}\n- Say it plainly.")


def test_cli_a_second_command_resumes(files, fake_client, capsys):
    assert main(command(files)) == 0
    capsys.readouterr()
    assert main(command(files)) == 0
    assert "already answered" in capsys.readouterr().err
    assert len(fake_client["client"].calls) == 0


def test_cli_exit_1_when_a_question_failed(files, monkeypatch, capsys):
    monkeypatch.setattr(
        "speakability_eval.cli.make_client",
        lambda config, allow_remote=False: AnswerFake(lambda m: LLMError("x", "timeout")),
    )
    assert main(command(files)) == 1
    assert "run the same command again" in capsys.readouterr().out


def test_cli_refusing_a_remote_endpoint_is_bad_input(files, tmp_path, capsys):
    cfg = tmp_path / "remote.toml"
    cfg.write_text('[llm]\nbase_url = "https://api.example.com/v1"\n', encoding="utf-8")
    assert main(command(files, "--config", str(cfg))) == 2
    assert "--allow-remote" in capsys.readouterr().err


def test_cli_passes_allow_remote_and_the_config_to_the_client(files, tmp_path, fake_client):
    cfg = tmp_path / "c.toml"
    cfg.write_text('[llm]\nmodel = "other-model"\ncontext_tokens = 8192\n', encoding="utf-8")
    assert main(command(files, "--config", str(cfg), "--allow-remote")) == 0
    assert fake_client["allow_remote"] is True and fake_client["config"].model == "other-model"


def test_cli_bad_input(files, fake_client, capsys):
    (files / "bad.jsonl").write_text("nope\n", encoding="utf-8")
    argv = command(files)
    argv[1] = str(files / "bad.jsonl")
    assert main(argv) == 2 and "line 1" in capsys.readouterr().err
    argv = command(files)
    argv[argv.index("--system") + 1] = str(files / "missing.txt")
    assert main(argv) == 2 and "cannot read" in capsys.readouterr().err
    argv = command(files, "--addendum", str(files / "missing.txt"))
    assert main(argv) == 2
    argv = command(files)
    (files / "blocker").write_text("x", encoding="utf-8")  # a file cannot hold a folder
    argv[argv.index("--out") + 1] = str(files / "blocker" / "a.jsonl")
    assert main(argv) == 2 and "cannot write" in capsys.readouterr().err
    assert fake_client["client"].calls == []


# --- the demo scenario ---------------------------------------------------------------------------


def scenario(name):
    return answers.load_questions(SUPPORT / f"{name}.jsonl")


def test_the_scenario_has_thirty_dev_and_thirty_held_out_questions():
    dev, held = scenario("dev"), scenario("heldout")
    assert len(dev) == len(held) == 30
    assert all(q.conversation_id.startswith("dev-") for q in dev)
    assert all(q.conversation_id.startswith("heldout-") for q in held)
    texts = [m for q in dev + held for m in q.user_messages]
    assert len(set(texts)) == 60  # no question twice, none shared between the splits
    assert all(len(q.user_messages) == 1 for q in dev + held)


def test_the_scenario_files_are_plain_text_and_survive_redaction_unchanged():
    # a remote endpoint redacts what it is sent: the invented facts must not be touched
    for name in ("system.txt", "knowledge.txt"):
        text = (SUPPORT / name).read_text(encoding="utf-8")
        assert redact(text) == text
    for q in scenario("dev") + scenario("heldout"):
        assert all(redact(m) == m for m in q.user_messages)


def test_the_scenario_uses_example_domains_only_and_asks_for_no_format():
    import re

    text = (SUPPORT / "knowledge.txt").read_text(encoding="utf-8")
    hosts = {h.rstrip(".,") for h in re.findall(r"https?://([^/\s]+)", text)}
    assert hosts and all(h.endswith(".example.com") for h in hosts)
    assert "@" not in text
    system = (SUPPORT / "system.txt").read_text(encoding="utf-8").lower()
    for word in ("markdown", "bullet", "list", "format", "emoji", "bold"):
        assert not re.search(rf"\b{word}", system), word
