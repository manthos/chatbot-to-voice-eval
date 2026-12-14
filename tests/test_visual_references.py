import pytest

from helpers import evidence_texts, run


@pytest.mark.parametrize(
    ("text", "flag", "span"),
    [
        ("See below for details.", "see_reference", "See below"),
        ("Please see the table for prices.", "see_reference", "see the table"),
        ("Refer to the attached summary.", "see_reference", "Refer to the attached"),
        ("See figure 3 for the layout.", "see_reference", "See figure 3"),
        ("Click here to continue.", "click_reference", "Click here"),
        ("Just tap the button.", "click_reference", "tap the"),
        ("As you can see, it works.", "as_shown", "As you can see"),
        ("The options are listed below.", "as_shown", "listed below"),
        ("Use the link below.", "as_shown", "link below"),
        ("The price is in the table.", "screen_location", "in the table"),
        ("It is on your screen now.", "screen_location", "on your screen"),
        ("I sent the attached file.", "attachment", "attached file"),
    ],
)
def test_positive(text, flag, span):
    r = run("visual_references", text)
    assert flag in r.flags
    assert span in evidence_texts(r)
    assert r.score <= 0.7
    assert r.suggested_fix


@pytest.mark.parametrize(
    "text",
    [
        "I see what you mean.",
        "See you tomorrow!",
        "You should see a doctor if it persists.",
        "Let me see if I can help.",
        "Temperatures below 50 degrees are fine, above average for May.",
        "Tap water is safe to drink here.",
        "Put it on the table by the door.",
        "He is a figure skating coach and I figure out the rest.",
        "The click-through rate is high.",
        "Can you see yourself using it?",
        "Prices are listed in euros.",
    ],
)
def test_false_positive_traps(text):
    r = run("visual_references", text)
    assert r.score == 1.0, r
    assert r.flags == ()


def test_each_reference_costs_and_repetition_is_capped():
    one = run("visual_references", "See below.")
    two = run("visual_references", "See below. Click here.")
    five = run("visual_references", "See below. " * 5)
    assert two.score < one.score < 1.0
    assert five.score == run("visual_references", "See below. " * 3).score
