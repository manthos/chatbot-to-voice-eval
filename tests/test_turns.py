from speakability_eval.schema import iter_messages
from speakability_eval.turns import JOINER, build_turns


def build(*rows):
    import json

    msgs = list(iter_messages(json.dumps(r) for r in rows))
    return build_turns(msgs)


def m(role, text, cid="c", **kw):
    return {"conversation_id": cid, "role": role, "text": text, **kw}


def test_consecutive_assistant_messages_merge_and_keep_boundaries():
    [conv] = build(m("user", "Hi"), m("assistant", "One."), m("assistant", "Two."))
    [turn] = conv.turns
    assert turn.text == f"One.{JOINER}Two."
    assert [turn.text[a:b] for a, b in turn.message_spans] == ["One.", "Two."]
    assert turn.line_numbers == (2, 3)
    assert turn.user_text == "Hi"


def test_new_turn_starts_at_user_message_after_assistant():
    [conv] = build(
        m("user", "a"), m("assistant", "A"), m("user", "b"), m("user", "c"), m("assistant", "B")
    )
    assert [t.text for t in conv.turns] == ["A", "B"]
    assert [t.turn_id for t in conv.turns] == [0, 1]
    assert [t.user_text for t in conv.turns] == ["a", "b\nc"]
    assert conv.context.user_texts == ("a", "b\nc")
    assert conv.context.turns == conv.turns


def test_assistant_first_has_empty_user_context():
    [conv] = build(m("assistant", "Welcome."))
    assert conv.turns[0].user_text == ""


def test_user_only_conversation_has_no_turns():
    [conv] = build(m("user", "hello?"))
    assert conv.turns == ()


def test_conversations_are_separate_and_elements_merge_with_language():
    a, b = build(
        m("user", "q", cid="x"),
        m("assistant", "r1", cid="x", elements=[{"type": "card"}]),
        m("user", "q", cid="y"),
        m("assistant", "r2", cid="x", elements=[{"type": "button"}], language="en"),
        m("assistant", "s", cid="y"),
    )
    [turn] = a.turns
    assert [e["type"] for e in turn.elements] == ["card", "button"]
    assert turn.language == "en"
    assert b.turns[0].conversation_id == "y"


def test_blank_assistant_messages_do_not_add_joiners():
    [conv] = build(
        m("user", "q"), m("assistant", "One."), m("assistant", "  "), m("assistant", "Two.")
    )
    assert conv.turns[0].text == f"One.{JOINER}Two."
    assert conv.turns[0].line_numbers == (2, 4)
