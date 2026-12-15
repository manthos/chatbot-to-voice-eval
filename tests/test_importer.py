"""import: converting other formats to the canonical log (no network, no model)."""

import json
import re
from pathlib import Path

import pytest

from speakability_eval import importer, scoring
from speakability_eval.cli import main
from speakability_eval.importer import ImportFormatError, convert
from speakability_eval.llm import redact, redact_counted
from speakability_eval.schema import load_log

EXAMPLES = Path(__file__).parents[1] / "examples" / "import"


def run(text, **kw):
    lines, result = convert(text, "in.txt", **kw)
    return [json.loads(line) for line in lines], result


def pairs(rows):
    return [(r["conversation_id"], r["role"], r["text"]) for r in rows]


def fails(text, **kw):
    with pytest.raises(ImportFormatError) as info:
        convert(text, "in.txt", **kw)
    return str(info.value)


# --- openai ---------------------------------------------------------------------------------


def test_a_json_array_of_messages_is_one_conversation_with_a_generated_id():
    rows, result = run(
        json.dumps([{"role": "user", "content": "hi"}, {"role": "ai", "content": "yo"}])
    )
    assert pairs(rows) == [("conv-0001", "user", "hi"), ("conv-0001", "assistant", "yo")]
    assert (result.format, result.detected, result.generated_ids) == ("openai", True, 1)


def test_an_object_with_messages_keeps_its_id():
    doc = {
        "id": "abc",
        "messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}],
    }
    rows, _ = run(json.dumps(doc))
    assert {r["conversation_id"] for r in rows} == {"abc"}


def test_several_conversations_in_an_array_and_in_jsonl():
    conv = lambda i: {"conversation_id": f"c{i}", "messages": [{"role": "user", "content": str(i)}]}  # noqa: E731
    as_array, _ = run(json.dumps([conv(1), conv(2)]))
    as_lines, _ = run(json.dumps(conv(1)) + "\n\n" + json.dumps(conv(2)) + "\n")
    assert pairs(as_array) == pairs(as_lines) == [("c1", "user", "1"), ("c2", "user", "2")]


def test_jsonl_lines_can_be_conversations_arrays_or_single_messages():
    text = "\n".join(
        json.dumps(x)
        for x in (
            {"messages": [{"role": "user", "content": "one"}], "id": "a"},
            [{"role": "user", "content": "two"}],
            {"role": "user", "content": "three"},
            {"role": "assistant", "content": "four"},
        )
    )
    rows, result = run(text)
    assert pairs(rows) == [
        ("a", "user", "one"),
        ("conv-0002", "user", "two"),
        ("conv-0003", "user", "three"),
        ("conv-0003", "assistant", "four"),
    ]
    assert result.conversations == 3


def test_a_conversations_key_holds_conversations_or_sharegpt_messages():
    nested = {"conversations": [{"messages": [{"role": "user", "content": "x"}]}]}
    sharegpt = {
        "id": "g1",
        "conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}],
    }
    assert pairs(run(json.dumps(nested))[0]) == [("conv-0001", "user", "x")]
    assert pairs(run(json.dumps(sharegpt))[0]) == [("g1", "user", "q"), ("g1", "assistant", "a")]


@pytest.mark.parametrize("word", ["human", "customer", "client", "Caller", "End-User"])
def test_user_role_variants(word):
    rows, _ = run(json.dumps([{"role": word, "content": "x"}]))
    assert rows[0]["role"] == "user"


@pytest.mark.parametrize("word", ["ai", "bot", "agent", "model", "Chatbot", "ASSISTANT "])
def test_assistant_role_variants(word):
    rows, _ = run(json.dumps([{"role": word, "content": "x"}]))
    assert rows[0]["role"] == "assistant"


def test_content_parts_keep_text_only_and_nested_parts_are_flattened():
    content = [
        {"type": "text", "text": "first"},
        {"type": "image_url", "image_url": {"url": "https://img.example.com/a.png"}},
        {"type": "output_text", "text": "second"},
        "third",
        [{"type": "text", "text": {"value": "fourth"}}, {"type": "tool_use", "name": "x"}],
        {"type": "refusal", "refusal": "no"},
    ]
    rows, result = run(json.dumps([{"role": "assistant", "content": content}]))
    assert rows[0]["text"] == "first\nsecond\nthird\nfourth"
    assert result.non_text_parts == 3
    assert any("3 non-text" in w for w in result.warnings)


def test_system_developer_and_tool_messages_are_skipped_and_counted():
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "developer", "content": "d"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
        {"role": "tool", "tool_call_id": "1", "content": "{}"},
        {"role": "function", "name": "f", "content": "x"},
        {"role": "assistant", "content": "a"},
    ]
    rows, result = run(json.dumps(msgs))
    assert [r["role"] for r in rows] == ["user", "assistant"]
    assert dict(result.skipped) == {"system": 1, "developer": 1, "tool": 2}
    assert dict(result.empty) == {"assistant": 1}
    assert result.messages_read == 7


def test_mixed_and_repeated_roles_keep_their_order():
    msgs = [
        {"role": r, "content": r + str(i)}
        for i, r in enumerate(["assistant", "user", "user", "assistant", "assistant"])
    ]
    rows, _ = run(json.dumps(msgs))
    assert [r["text"] for r in rows] == ["assistant0", "user1", "user2", "assistant3", "assistant4"]


def test_an_unknown_role_names_the_line_and_what_was_expected():
    text = (
        json.dumps({"role": "user", "content": "a"})
        + "\n"
        + json.dumps({"role": "critic", "content": "b"})
    )
    msg = fails(text)
    assert (
        msg.startswith("in.txt: line 2:") and "'critic'" in msg and '"user" or "assistant"' in msg
    )


def test_a_message_without_content_or_with_odd_content_is_an_error_with_its_place():
    assert "item 1, message 1" in fails(json.dumps([{"messages": [{"role": "user"}]}]))
    assert "string or a list of parts, got a number" in fails(
        json.dumps([{"role": "user", "content": 5}])
    )
    assert "got a string" in fails(json.dumps([{"messages": ["x"]}]))
    assert "expected a message" in fails(json.dumps([{"foo": 1}]))


def test_invalid_json_reports_the_line():
    assert "line 2: invalid JSON" in fails('{"role": "user", "content": "a"}\n{"role": ')
    # a pretty-printed array that breaks: the document's own line
    assert "line 3: invalid JSON" in fails('[\n  {"role": "user", "content": "a"},\n  ,\n]\n')


def test_numeric_ids_and_timestamps_become_strings():
    rows, _ = run(
        json.dumps(
            {"id": 7, "messages": [{"role": "user", "content": "a", "created_at": 1700000000}]}
        )
    )
    assert rows[0]["conversation_id"] == "7" and rows[0]["timestamp"] == "1700000000"


# --- jsonl (flat) ---------------------------------------------------------------------------


def test_flat_lines_are_grouped_by_id_and_keep_the_optional_fields():
    text = "\n".join(
        json.dumps(x)
        for x in (
            {"conversation_id": "a", "role": "human", "text": "q", "language": "en"},
            {"conversation_id": "b", "role": "user", "text": "r"},
            {"conversation_id": "a", "role": "bot", "text": "s", "elements": [{"type": "link"}]},
        )
    )
    rows, result = run(text)
    assert result.format == "jsonl"
    assert pairs(rows) == [("a", "user", "q"), ("a", "assistant", "s"), ("b", "user", "r")]
    assert rows[0]["language"] == "en" and rows[1]["elements"] == [{"type": "link"}]


def test_a_forced_jsonl_reader_rejects_conversations_and_bad_optional_fields():
    assert "--format openai" in fails(json.dumps({"messages": []}), fmt="jsonl")
    assert '"elements"' in fails(
        json.dumps({"role": "user", "text": "a", "elements": [1]}), fmt="jsonl"
    )
    assert "one message object per line" in fails(
        json.dumps([{"role": "user", "text": "a"}]), fmt="jsonl"
    )
    rows, _ = run(json.dumps({"role": "user", "text": "one line only"}), fmt="jsonl")
    assert rows[0]["text"] == "one line only"


# --- transcript -----------------------------------------------------------------------------


def test_transcript_labels_and_multiline_messages():
    text = (
        "User: first\nsecond line\n\nthird after a blank line\n"
        "Assistant: **ok**\n- a\n- b\n"
        "Human: again\nAI: yes\nCustomer: x\nAgent: y\nQ: one\nA: two\n"
    )
    rows, result = run(text)
    assert result.format == "transcript"
    assert rows[0]["text"] == "first\nsecond line\n\nthird after a blank line"
    assert rows[1]["text"] == "**ok**\n- a\n- b"
    assert [r["role"] for r in rows] == ["user", "assistant"] * 4


def test_markdown_bold_labels_and_timestamps():
    rows, _ = run("**User:** hi\n**Assistant**: hello\n[09:15] Human: later\n(10:02:11) AI: yes")
    assert [r["text"] for r in rows] == ["hi", "hello", "later", "yes"]
    assert [r.get("timestamp") for r in rows] == [None, None, "09:15", "10:02:11"]


def test_only_known_labels_open_a_message():
    rows, _ = run(
        "User: how do I reset it?\nAssistant: Steps:\nNote: unplug it first\nWarning: wait"
    )
    assert len(rows) == 2 and rows[1]["text"] == "Steps:\nNote: unplug it first\nWarning: wait"


def test_conversations_split_on_dashes_and_on_two_blank_lines():
    base = "User: a\nAssistant: b\n"
    for sep in ("\n---\n\n", "\n\n\n", "\n***\n"):
        rows, result = run(base + sep + "User: c\nAssistant: d\n")
        assert result.conversations == 2, repr(sep)
        assert [r["conversation_id"] for r in rows] == ["conv-0001"] * 2 + ["conv-0002"] * 2


def test_a_blank_line_between_conversations_written_on_consecutive_lines():
    rows, result = run("User: a\nAssistant: b\n\nUser: c\nAssistant: d\n\nUser: e\nAssistant: f")
    assert result.conversations == 3 and "blank lines" in result.detail


def test_single_blank_lines_between_messages_stay_one_conversation():
    rows, result = run("User: a\n\nAssistant: b\n\nUser: c\n\nAssistant: d\n")
    assert result.conversations == 1 and len(rows) == 4


def test_a_rule_inside_an_answer_and_blank_lines_in_code_are_not_separators():
    text = (
        "User: a\nAssistant: part one\n---\npart two\n\n\n"
        "User: next\nAssistant: ```\nx\n\n\ny\n```\nUser: z"
    )
    rows, result = run(text)
    assert result.conversations == 2  # only the two blank lines before "User: next"
    assert rows[1]["text"] == "part one\n---\npart two"
    assert "x\n\n\ny" in rows[3]["text"]


def test_text_before_the_first_label_is_ignored_and_warned_about():
    rows, result = run("Exported 2026-01-05\n\nUser: hi\nAssistant: yo")
    assert len(rows) == 2 and result.ignored_lines == 1
    assert any("outside any message" in w for w in result.warnings)


def test_a_transcript_with_no_labels_is_an_error_that_says_what_to_add():
    assert "expected lines starting with a label" in fails(
        "User - hi\nBot - yo\n", fmt="transcript"
    )


def test_system_labels_are_counted_not_written():
    rows, result = run("System: be nice\nUser: hi\nAssistant: yo")
    assert len(rows) == 2 and result.skipped["system"] == 1


# --- csv ------------------------------------------------------------------------------------


def test_csv_columns_are_found_by_their_usual_names():
    rows, result = run("Session,Speaker,Message,Sent at\ns1,Customer,hi,t1\ns1,Agent,yo,t2\n")
    assert result.format == "csv"
    assert pairs(rows) == [("s1", "user", "hi"), ("s1", "assistant", "yo")]
    assert rows[0]["timestamp"] == "t1"


def test_csv_columns_can_be_named_or_numbered():
    text = "a;b;c;d\nx;user;ignored;hello\nx;bot;ignored;world\n"
    named, _ = run(text, cols={"conversation": "a", "role": "B", "text": "d"})
    numbered, _ = run(text, cols={"conversation": "1", "role": "2", "text": "4"})
    assert pairs(named) == pairs(numbered) == [("x", "user", "hello"), ("x", "assistant", "world")]


def test_csv_quoted_fields_with_newlines_quotes_delimiters_and_crlf():
    text = (
        'id,role,text\r\n1,user,"line one\r\nline two, with a comma"\r\n'
        '1,assistant,"say ""hi"""\r\n'
    )
    rows, _ = run(text)
    assert rows[0]["text"] == "line one\nline two, with a comma"
    assert rows[1]["text"] == 'say "hi"'


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_csv_delimiters(delimiter):
    rows, result = run(
        delimiter.join(["id", "role", "text"]) + "\n" + delimiter.join(["1", "user", "hi"])
    )
    assert result.format == "csv" and rows[0]["text"] == "hi"


def test_csv_without_a_conversation_column_is_one_conversation_with_a_warning():
    rows, result = run("role,text\nuser,a\nassistant,b\n")
    assert {r["conversation_id"] for r in rows} == {"conv-0001"}
    assert any("no conversation column" in w for w in result.warnings)


def test_csv_rows_of_one_conversation_need_not_be_adjacent():
    rows, _ = run("conversation_id,role,text\na,user,1\nb,user,2\na,assistant,3\n")
    assert [r["conversation_id"] for r in rows] == ["a", "a", "b"]


def test_csv_errors_name_the_row_and_what_was_expected():
    head = "conversation_id,role,text\n"
    msg = fails(head + "1,user,ok\n1,wizard,x\n", fmt="csv")
    assert "row 3" in msg and "'wizard'" in msg and "'role'" in msg
    msg = fails(head + ",user,x\n", fmt="csv")
    assert "row 2" in msg and "expected a conversation id" in msg and "empty cell" in msg
    assert "has 1 column(s), expected at least 3" in fails(head + "only\n", fmt="csv")
    # a quoted newline moves the line, not the row
    assert "row 3 (line 4)" in fails(head + '1,user,"a\nb"\n1,boss,x\n', fmt="csv")


def test_csv_with_unusable_headers_says_which_option_to_use():
    msg = fails("who,says\nuser,hi\n")
    assert "--col-role" in msg and "'who', 'says'" in msg
    assert "--col-text 'x' is not a column" in fails("a,role,text\n", fmt="csv", cols={"text": "x"})
    assert "same column" in fails("a,role,text\n", fmt="csv", cols={"role": "text"})


def test_csv_header_only_and_missing_cells():
    assert "nothing to import" in fails("id,role,text\n")
    rows, result = run("id,role,text\n1,user,hi\n1,assistant,\n\n1,assistant,yo\n")
    assert [r["text"] for r in rows] == ["hi", "yo"] and result.empty["assistant"] == 1


# --- detection and files --------------------------------------------------------------------


def test_each_format_is_detected_from_the_content():
    detect = lambda t: importer.detect(t, "f")  # noqa: E731
    assert detect('[{"role": "user", "content": "a"}]') == "openai"
    assert detect('{"messages": []}') == "openai"
    assert detect('{"role": "user", "text": "a"}\n{"role": "bot", "text": "b"}') == "jsonl"
    assert detect('{"role": "user", "content": "a"}\n{"role": "bot", "content": "b"}') == "openai"
    assert detect("id,role,text\n1,user,a") == "csv"
    assert detect("User: a\nBot: b") == "transcript"
    assert detect("[09:15] User: a\n[09:16] Bot: b") == "transcript"  # starts with a bracket


def test_an_undetectable_input_is_an_error_naming_the_file():
    msg = fails("hello there\nthis is not a log\n")
    assert msg.startswith("in.txt: could not tell the format")


def test_an_empty_or_blank_file_is_an_error():
    assert "the file is empty" in fails("")
    assert "the file is empty" in fails("  \n\r\n\t")


def test_nothing_to_import_when_only_system_or_empty_messages_remain():
    msg = fails(json.dumps([{"role": "system", "content": "x"}, {"role": "user", "content": " "}]))
    assert "nothing to import" in msg and "1 skipped" in msg and "1 empty" in msg


def test_unicode_is_kept_and_a_lone_surrogate_is_replaced(tmp_path):
    src = tmp_path / "u.json"
    src.write_text(
        json.dumps(
            [
                {"role": "user", "content": "Café ☕ 你好 \U0001f600"},
                {"role": "assistant", "content": "bad \\ud800 here"},
            ]
        ).replace("\\\\ud800", "\\ud800"),
        encoding="utf-8",
    )
    out = tmp_path / "u.out.jsonl"
    importer.import_file(str(src), str(out))
    rows = load_log(out)
    assert rows[0].text == "Café ☕ 你好 \U0001f600"
    assert rows[1].text == "bad � here"
    assert "Café" in out.read_text(encoding="utf-8")  # written as text, not escaped


def test_crlf_in_transcripts_and_in_json_strings(tmp_path):
    rows, _ = run("User: a\r\nsecond\r\nAssistant: b\r\n")
    assert rows[0]["text"] == "a\nsecond"
    rows, _ = run(json.dumps([{"role": "user", "content": "x\r\ny\rz"}]))
    assert rows[0]["text"] == "x\ny\nz"


def test_a_byte_order_mark_and_non_utf8_bytes(tmp_path):
    bom = tmp_path / "bom.csv"
    bom.write_bytes(b"\xef\xbb\xbfid,role,text\r\n1,user,hi\r\n")
    out = tmp_path / "o.jsonl"
    result = importer.import_file(str(bom), str(out))
    assert result.format == "csv" and load_log(out)[0].text == "hi"
    bad = tmp_path / "bad.txt"
    bad.write_bytes(b"User: caf\xe9\n")
    with pytest.raises(ImportFormatError, match="not UTF-8 text .*offset 9"):
        importer.import_file(str(bad), str(out))


def test_the_output_may_not_be_the_input(tmp_path):
    src = tmp_path / "log.txt"
    src.write_text("User: a\nBot: b\n")
    with pytest.raises(ImportFormatError, match="--out is the input file"):
        importer.import_file(str(src), str(src))
    assert src.read_text() == "User: a\nBot: b\n"


def test_col_options_need_csv():
    assert "csv input only" in fails("User: a\nBot: b", fmt="transcript", cols={"role": "who"})
    assert "csv input only" in fails("[]", fmt="openai", cols={"text": "x"})


def test_a_forced_format_that_does_not_fit_says_why():
    assert "no message labels" in fails("id,role,text\n1,user,a", fmt="transcript")
    assert "invalid JSON" in fails("User: a\nBot: b", fmt="openai")


# --- warnings -------------------------------------------------------------------------------


def test_an_assistant_only_export_is_imported_with_a_warning():
    rows, result = run(
        json.dumps([{"role": "assistant", "content": "a"}, {"role": "assistant", "content": "b"}])
    )
    assert len(rows) == 2
    assert any("no user messages" in w and "interruption_robustness" in w for w in result.warnings)


def test_some_conversations_without_a_user_message_are_counted():
    text = "\n".join(
        json.dumps(x)
        for x in (
            {
                "id": "a",
                "messages": [
                    {"role": "user", "content": "q"},
                    {"role": "assistant", "content": "a"},
                ],
            },
            {"id": "b", "messages": [{"role": "assistant", "content": "a"}]},
        )
    )
    _, result = run(text)
    assert any("1 of 2 conversation(s) have no user message" in w for w in result.warnings)


def test_a_user_only_export_warns_that_there_is_nothing_to_score():
    _, result = run("User: a\nUser: b")
    assert any("no assistant messages" in w for w in result.warnings)


# --- ids ------------------------------------------------------------------------------------


def test_generated_ids_are_stable_and_follow_the_input_position():
    text = "\n".join(
        json.dumps({"messages": [{"role": r, "content": c}]})
        for r, c in (("user", "a"), ("system", "x"), ("user", "b"), ("user", "c"))
    )
    first, _ = run(text)
    again, _ = run(text)
    assert first == again
    assert [r["conversation_id"] for r in first] == ["conv-0001", "conv-0003", "conv-0004"]
    sampled, _ = run(text, sample=2, seed=1)
    assert all(r["conversation_id"] in {"conv-0001", "conv-0003", "conv-0004"} for r in sampled)


def test_a_repeated_conversation_id_gets_a_suffix_and_a_warning():
    text = json.dumps(
        [
            {"id": "x", "messages": [{"role": "user", "content": "1"}]},
            {"id": "x", "messages": [{"role": "user", "content": "2"}]},
        ]
    )
    rows, result = run(text)
    assert [r["conversation_id"] for r in rows] == ["x", "x-2"]
    assert any("used twice" in w for w in result.warnings)


def test_a_generated_id_never_collides_with_an_explicit_one():
    text = json.dumps(
        [
            {"id": "conv-0002", "messages": [{"role": "user", "content": "1"}]},
            {"messages": [{"role": "user", "content": "2"}]},
        ]
    )
    rows, _ = run(text)
    assert len({r["conversation_id"] for r in rows}) == 2


# --- sampling -------------------------------------------------------------------------------


def many(n):
    return json.dumps(
        [{"id": f"c{i:02d}", "messages": [{"role": "user", "content": str(i)}]} for i in range(n)]
    )


def test_sampling_keeps_n_conversations_in_input_order_and_repeats():
    a, result = run(many(20), sample=5, seed=7)
    b, _ = run(many(20), sample=5, seed=7)
    ids = [r["conversation_id"] for r in a]
    assert a == b and len(ids) == 5 and ids == sorted(ids)
    assert (result.sampled_from, result.sample_size, result.seed) == (20, 5, 7)


def test_the_seed_changes_the_choice_and_a_large_n_keeps_everything():
    choices = {
        tuple(r["conversation_id"] for r in run(many(20), sample=5, seed=s)[0]) for s in range(6)
    }
    assert len(choices) > 1
    assert len(run(many(20), sample=50)[0]) == 20


def test_the_sample_does_not_depend_on_the_order_of_the_input():
    forward = {r["conversation_id"] for r in run(many(20), sample=6, seed=2)[0]}
    reordered = json.dumps(list(reversed(json.loads(many(20)))))
    assert {r["conversation_id"] for r in run(reordered, sample=6, seed=2)[0]} == forward


# --- redaction ------------------------------------------------------------------------------


def test_redact_counted_matches_redact_exactly():
    for text in (
        "mail a.b@example.com, call 555-010-0199 or +44 20 7946 0958, ref ORD-20260105-77XK2P3Q",
        "on 2026-01-05 at 14:30, 123456789 and 12345678, a 5-7 day wait",
        "nothing to see here",
    ):
        assert redact_counted(text)[0] == redact(text)


def test_redaction_counts_each_kind_and_keeps_everything_else():
    text = (
        "Write to jane.doe@example.com or help@example.com, call 555-010-0199, "
        "ref ORD-20260105-77XK2P3Q, card 4111 1111 1111 1111 or 4111111111111111, "
        "meet on 2026-01-05 at 14:30 for 5-7 days. **Bold** <b>html</b>"
    )
    rows, result = run(json.dumps([{"role": "user", "content": text}]), redact=True)
    assert dict(result.redactions) == {"email": 2, "phone": 1, "id": 1, "card": 2}
    assert rows[0]["text"] == (
        "Write to [email] or [email], call [phone], ref [id], card [card] or [card], "
        "meet on 2026-01-05 at 14:30 for 5-7 days. **Bold** <b>html</b>"
    )


def test_card_like_numbers_do_not_eat_dates_or_short_numbers():
    text = "2026-01-05 2026-01-06 and 1234 5678 and 1000 2000 3000 and 12/25"
    rows, result = run(json.dumps([{"role": "user", "content": text}]), redact=True)
    assert rows[0]["text"] == text and not result.redactions["card"]


def test_redaction_reaches_elements_and_replaces_ids_that_hold_personal_data():
    msgs = [
        {"conversation_id": "jane.doe@example.com", "role": "user", "text": "hi"},
        {
            "conversation_id": "jane.doe@example.com",
            "role": "assistant",
            "text": "yo",
            "elements": [{"type": "link", "url": "mailto:help@example.com", "n": 3}],
        },
    ]
    rows, result = run("\n".join(json.dumps(m) for m in msgs), redact=True)
    assert rows[0]["conversation_id"] == "conv-0001" and result.ids_replaced == 1
    assert rows[1]["elements"] == [{"type": "link", "url": "mailto:[email]", "n": 3}]
    assert "jane" not in json.dumps(rows)
    assert result.redactions["email"] == 1  # the id's own match is not counted


def test_without_redact_nothing_is_changed_and_nothing_counted():
    rows, result = run(json.dumps([{"role": "user", "content": "jane.doe@example.com"}]))
    assert rows[0]["text"] == "jane.doe@example.com" and not result.redacted


def test_the_report_says_redaction_is_heuristic_only_when_it_ran():
    _, result = run(json.dumps([{"role": "user", "content": "a@example.com"}]), redact=True)
    text = importer.format_result(result, "in", "out")
    assert "heuristic and not a privacy guarantee" in text and "1 email" in text
    _, plain = run(json.dumps([{"role": "user", "content": "a"}]))
    assert "privacy" not in importer.format_result(plain, "in", "out")


# --- the command ----------------------------------------------------------------------------

EXAMPLE_FILES = sorted(p.name for p in EXAMPLES.iterdir())
EXPECTED = {  # file: (format, conversations, messages)
    "openai-chat.json": ("openai", 2, 6),
    "openai-messy.jsonl": ("openai", 3, 6),
    "flat.jsonl": ("jsonl", 2, 4),
    "flat-messy.jsonl": ("jsonl", 2, 4),
    "transcript.txt": ("transcript", 2, 6),
    "transcript-messy.txt": ("transcript", 3, 8),
    "support.csv": ("csv", 2, 4),
    "messy.csv": ("csv", 2, 4),
}


def test_every_example_has_an_expectation():
    assert set(EXAMPLE_FILES) == set(EXPECTED)


@pytest.mark.parametrize("name", EXAMPLE_FILES)
@pytest.mark.parametrize("redact_flag", [False, True])
def test_each_example_imports_validates_and_runs(name, redact_flag, tmp_path, capsys):
    out = tmp_path / "out.jsonl"
    argv = ["import", str(EXAMPLES / name), "--out", str(out)] + (
        ["--redact"] if redact_flag else []
    )
    assert main(argv) == 0
    shown = capsys.readouterr().out
    fmt, convs, msgs = EXPECTED[name]
    assert f"Format: {fmt} (detected" in shown
    assert f"Wrote {msgs} message(s)" in shown and f"in {convs} conversation(s)" in shown
    assert main(["validate", str(out)]) == 0
    assert main(["run", str(out)]) in (0, 1)  # scored; 1 only means many turns are flagged
    assert ("heuristic and not a privacy guarantee" in shown) == redact_flag
    if redact_flag:
        body = out.read_text(encoding="utf-8")
        assert not re.search(r"@example\.com|555-010|4111", body)


def test_the_messy_examples_exercise_what_they_are_for(capsys):
    _, r = convert((EXAMPLES / "openai-messy.jsonl").read_text(), "f")
    assert (
        dict(r.skipped) == {"system": 1, "developer": 1, "tool": 1} and r.dropped_conversations == 1
    )
    assert r.non_text_parts == 1 and sum(r.empty.values()) == 2
    _, r = convert((EXAMPLES / "messy.csv").read_text(encoding="utf-8"), "f")
    assert "delimiter ';'" in r.detail and r.skipped["system"] == 1 and r.empty["assistant"] == 1


def test_cli_errors_exit_2_and_write_nothing(tmp_path, capsys):
    out = tmp_path / "o.jsonl"
    empty = tmp_path / "empty.txt"
    empty.write_text("")
    assert main(["import", str(empty), "--out", str(out)]) == 2
    assert "empty.txt: the file is empty" in capsys.readouterr().err
    assert main(["import", str(tmp_path / "missing.json"), "--out", str(out)]) == 2
    assert "cannot read" in capsys.readouterr().err
    good = tmp_path / "g.txt"
    good.write_text("User: a\nBot: b\n")
    (tmp_path / "blocker").write_text("x", encoding="utf-8")  # a file cannot hold a folder
    assert main(["import", str(good), "--out", str(tmp_path / "blocker" / "dir.jsonl")]) == 2
    assert "cannot write" in capsys.readouterr().err
    assert main(["import", str(good), "--out", str(out), "--seed", "3"]) == 2
    assert "--seed needs --sample" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("bad", ["0", "-2", "x"])
def test_sample_must_be_a_positive_number(bad, tmp_path):
    with pytest.raises(SystemExit) as stop:
        main(["import", "x", "--out", str(tmp_path / "o"), "--sample", bad])
    assert stop.value.code == 2


def test_the_command_samples_redacts_and_reads_columns(tmp_path, capsys):
    src = tmp_path / "t.csv"
    src.write_text(
        "who,says,thread\nuser,mail me at a@example.com,t1\nbot,ok,t1\nuser,x,t2\nbot,y,t2\n"
    )
    out = tmp_path / "o.jsonl"
    argv = ["import", str(src), "--out", str(out), "--col-role", "who", "--col-text", "says"]
    assert (
        main(argv + ["--col-conversation", "thread", "--redact", "--sample", "1", "--seed", "4"])
        == 0
    )
    shown = capsys.readouterr().out
    assert "Format: csv (chosen" in shown and "Sampled 1 of 2 conversation(s) (seed 4)" in shown
    assert len(load_log(out)) == 2
    assert main(["validate", str(out)]) == 0


def test_the_default_seed_is_the_documented_constant():
    _, result = run(many(5), sample=2)
    assert result.seed == scoring.IMPORT_DEFAULT_SEED
