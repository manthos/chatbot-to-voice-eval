import pytest

from helpers import METRICS, evidence_texts, make_turn, run
from speakability_eval.metrics.base import Context


def test_element_without_spoken_equivalent_is_flagged():
    r = run(
        "rich_elements",
        "Here you go.",
        elements=[{"type": "card", "title": "Reset guide"}, {"type": "button"}],
    )
    assert r.flags == ("element[0]:card:Reset guide", "element[1]:button")
    assert r.score == pytest.approx(0.4)
    assert r.evidence == ()  # elements have no offsets in the text
    assert "cards, buttons" in r.suggested_fix


def test_element_whose_label_is_spoken_is_fine():
    r = run(
        "rich_elements",
        "I can send you the Reset Guide by text.",
        elements=[{"type": "card", "title": "reset guide"}],
    )
    assert r.score == 1.0
    assert r.flags == ()


def test_structural_and_unknown_element_types_are_not_scored_here():
    r = run("rich_elements", "Hi.", elements=[{"type": "list"}, {"type": "table"}, {"type": "x"}])
    assert r.score == 1.0


def test_element_only_turn_applies():
    m = METRICS["rich_elements"]
    turn = make_turn("", elements=[{"type": "card"}])
    assert m.applies_to(turn, Context())
    assert not m.applies_to(make_turn(""), Context())
    assert m.score(turn, Context()).score < 1.0


@pytest.mark.parametrize(
    ("text", "flag", "span"),
    [
        ("Look: ![a map](http://x/map.png) there.", "text_image", "![a map](http://x/map.png)"),
        ("Read [our guide](http://x/g) now.", "text_link", "[our guide](http://x/g)"),
        ('Press <button class="go">Go</button>.', "html_ui", '<button class="go">'),
        ("Choose: [Yes] [No]", "bracket_buttons", "[Yes] [No]"),
        ("Choose [[Confirm]] now", "bracket_buttons", "[[Confirm]]"),
        ("It is safe [1] and cheap [2].", "citation_marker", "[1]"),
    ],
)
def test_text_patterns(text, flag, span):
    r = run("rich_elements", text)
    assert flag in r.flags
    assert span in evidence_texts(r)
    assert r.score < 1.0


@pytest.mark.parametrize(
    "text",
    [
        "The word [sic] appears once.",
        "Use items 1 and 2 [as noted].",
        "We have buttons and cards in the shop, and a link to the past.",
        "Press the green button on the remote.",
        "Array index a[1] is zero.",
    ],
)
def test_false_positive_traps(text):
    r = run("rich_elements", text)
    if "a[1]" in text:  # a bare index looks like a citation marker; documented limit
        assert r.flags == ("citation_marker",)
    else:
        assert r.score == 1.0, r
