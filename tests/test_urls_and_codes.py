import pytest

from helpers import evidence_texts, run
from speakability_eval.metrics.builtin.urls_and_codes import is_code


@pytest.mark.parametrize(
    ("text", "flag", "span"),
    [
        (
            "Visit https://example.com/help/reset?id=8841.",
            "url",
            "https://example.com/help/reset?id=8841",
        ),
        ("Go to www.example.org for more.", "url", "www.example.org"),
        ("See support.example.com/faq today.", "url", "support.example.com/faq"),
        ("Write to jane.doe@example.com soon.", "email", "jane.doe@example.com"),
        ("Your ticket is TXN9928X1 okay.", "code", "TXN9928X1"),
        ("Order 8841-AB32 shipped.", "code", "8841-AB32"),
        (
            "Id 550e8400-e29b-41d4-a716-446655440000 matched.",
            "code",
            "550e8400-e29b-41d4-a716-446655440000",
        ),
        ("Account 123456789012 is active.", "code", "123456789012"),
        ("Card 1234-5678-9012-3456 declined.", "code", "1234-5678-9012-3456"),
    ],
)
def test_positive(text, flag, span):
    r = run("urls_and_codes", text)
    assert r.flags == (flag,)
    assert evidence_texts(r) == [span]
    assert r.score < 1.0
    assert r.suggested_fix


@pytest.mark.parametrize(
    "text",
    [
        "e.g. a 5-year-old, i.e. a child, in a 24-hour shop.",
        "Your appointment is on 2026-01-05 at 14:30, room B-12.",
        "Call 555-123-4567 or 1-800-555-0199.",
        "A 10000mAh battery, 1080p video, COVID-19, a 100-year-old house.",
        "Internationalization and responsibilities are long words.",
        "Dr. Evans said it works. Thanks.Okay",
        "It takes 2026 steps and 123456 points.",
        "Use node.js or file.py today.",
    ],
)
def test_false_positive_traps(text):
    r = run("urls_and_codes", text)
    assert r.score == 1.0, r
    assert r.flags == ()


def test_trailing_punctuation_is_not_part_of_url():
    r = run("urls_and_codes", "(see https://example.com/a), then go.")
    assert evidence_texts(r) == ["https://example.com/a"]


def test_email_is_not_also_a_url():
    r = run("urls_and_codes", "Mail jane@example.com now.")
    assert r.flags == ("email",)
    assert len(r.evidence) == 1


def test_longer_url_costs_more():
    short = run("urls_and_codes", "Go to https://a.example.com now.")
    long = run("urls_and_codes", "Go to https://a.example.com/very/long/path/to/some/page?x=1 now.")
    assert long.score < short.score


def test_code_requested_by_user_is_lenient_and_flagged():
    text = "Your confirmation number is TXN9928X1."
    strict = run("urls_and_codes", text, user_text="Hello")
    lenient = run("urls_and_codes", text, user_text="What is my confirmation number?")
    assert strict.flags == ("code",)
    assert lenient.flags == ("code_requested",)
    assert strict.score < lenient.score < 1.0
    assert evidence_texts(lenient) == ["TXN9928X1"]
    assert lenient.evidence[0].label == "code (lenient: requested)"
    assert "groups of three or four" in lenient.suggested_fix


def test_url_and_email_requested_are_lenient():
    url = run("urls_and_codes", "It is www.example.com.", user_text="What's your website?")
    mail = run("urls_and_codes", "It is a@example.com.", user_text="Tell me your email address")
    assert url.flags == ("url_requested",)
    assert mail.flags == ("email_requested",)


def test_request_for_other_thing_is_not_lenient():
    r = run("urls_and_codes", "Go to www.example.com.", user_text="What are your opening hours?")
    assert r.flags == ("url",)


def test_note_down_cue_is_lenient():
    text = "Please write this down: TXN9928X1. You will need it later."
    r = run("urls_and_codes", text, user_text="ok")
    assert r.flags == ("code_note_down",)
    far = run("urls_and_codes", "Write this down. " + "x " * 80 + "TXN9928X1.", user_text="ok")
    assert far.flags == ("code",)


@pytest.mark.parametrize(
    ("token", "expected"),
    [("TXN9928X1", True), ("8841-AB32", True), ("5-year-old", False), ("short1", False)],
)
def test_is_code(token, expected):
    assert is_code(token) is expected
