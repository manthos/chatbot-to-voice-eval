"""export-replay: the user messages of each conversation, one entry per answered turn."""

import json
from pathlib import Path

from speakability_eval import replay
from speakability_eval.cli import main
from speakability_eval.schema import Message, load_log

EXAMPLES = Path(__file__).parents[1] / "examples"


def msgs(*rows):
    return [Message(c, r, t, line_no=i + 1) for i, (c, r, t) in enumerate(rows)]


def test_one_row_per_conversation_with_the_user_messages_in_order():
    rows, skipped = replay.replay_rows(
        msgs(
            ("a", "user", "first"),
            ("a", "assistant", "answer 1"),
            ("b", "user", "other"),
            ("b", "assistant", "answer"),
            ("a", "user", "second"),
            ("a", "assistant", "answer 2"),
        )
    )
    assert skipped == 0
    assert rows == [
        {"conversation_id": "a", "user_messages": ["first", "second"]},
        {"conversation_id": "b", "user_messages": ["other"]},
    ]


def test_the_entries_are_exactly_the_user_text_compare_pairs_on():
    rows, _ = replay.replay_rows(
        msgs(
            ("a", "user", "one"),
            ("a", "user", "two"),
            ("a", "assistant", "x"),
            ("a", "assistant", "y"),
            ("a", "user", "three"),
            ("a", "assistant", "z"),
        )
    )
    # consecutive user messages are one turn's user text; consecutive answers are one turn
    assert rows == [{"conversation_id": "a", "user_messages": ["one\ntwo", "three"]}]


def test_an_assistant_opener_is_an_empty_entry_and_unanswered_text_is_left_out():
    rows, skipped = replay.replay_rows(
        msgs(
            ("a", "assistant", "Hello, how can I help?"),
            ("a", "user", "my question"),
            ("a", "assistant", "answer"),
            ("a", "user", "no answer to this"),
            ("b", "user", "nobody answered"),
        )
    )
    assert rows == [{"conversation_id": "a", "user_messages": ["", "my question"]}]
    assert skipped == 1


def test_format_is_jsonl_and_keeps_unicode():
    text = replay.format_replay([{"conversation_id": "é", "user_messages": ["ça va?"]}])
    assert text.endswith("\n") and "ça va?" in text
    assert json.loads(text) == {"conversation_id": "é", "user_messages": ["ça va?"]}


def test_cli_writes_a_file_or_standard_output(tmp_path, capsys):
    out = tmp_path / "questions.jsonl"
    assert main(["export-replay", str(EXAMPLES / "before.jsonl"), "--out", str(out)]) == 0
    assert "5 conversation(s), 6 user message(s)" in capsys.readouterr().out
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert rows[0] == {
        "conversation_id": "reset-1",
        "user_messages": ["How do I reset my router?", "And how long does it take?"],
    }
    assert main(["export-replay", str(EXAMPLES / "before.jsonl")]) == 0
    assert capsys.readouterr().out == out.read_text(encoding="utf-8")


def test_the_questions_of_the_example_logs_match_so_compare_can_pair_them():
    before, _ = replay.replay_rows(load_log(EXAMPLES / "before.jsonl"))
    after, _ = replay.replay_rows(load_log(EXAMPLES / "after.jsonl"))
    assert before == after


def test_cli_errors(tmp_path, capsys):
    assert main(["export-replay", str(tmp_path / "missing.jsonl")]) == 2
    assert "cannot read" in capsys.readouterr().err
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n", encoding="utf-8")
    assert main(["export-replay", str(bad)]) == 2
    assert "line 1" in capsys.readouterr().err
    only_users = tmp_path / "users.jsonl"
    only_users.write_text(
        json.dumps({"conversation_id": "c", "role": "user", "text": "hi"}) + "\n", encoding="utf-8"
    )
    assert main(["export-replay", str(only_users)]) == 2
    assert "no conversation has an assistant answer" in capsys.readouterr().err
    (tmp_path / "blocker").write_text("x", encoding="utf-8")  # a file cannot hold a folder
    assert (
        main(
            [
                "export-replay",
                str(EXAMPLES / "before.jsonl"),
                "--out",
                str(tmp_path / "blocker" / "y"),
            ]
        )
        == 2
    )
    assert "cannot write" in capsys.readouterr().err
