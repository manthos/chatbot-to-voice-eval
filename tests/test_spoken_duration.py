import pytest

from helpers import evidence_texts, run
from speakability_eval import scoring
from speakability_eval.metrics.builtin.spoken_duration import (
    number_words,
    sentences,
    spoken_words,
    strip_markup,
)

ID = "spoken_duration"


def words(n):
    return " ".join(["word"] * n)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello there.", 2),
        ("It's fine, really; truly!", 4),
        ("well-known fact", 3),
        ("25%", 3),  # twenty five percent
        ("$12", 2),  # approximation: dollars, twelve
        ("In 2026", 5),  # in two thousand twenty six
        ("1,234,567", 11),
        ("007", 3),
        ("3.14", 4),  # three point one four
        ("at 14:30", 3),  # at fourteen thirty
        ("123456789012345", 15),  # too long to read as one number: digit by digit
        ("Fish & chips", 3),
    ],
)
def test_spoken_word_estimates(text, expected):
    assert spoken_words(text) == expected


@pytest.mark.parametrize(
    ("digits", "expected"),
    [
        ("0", 1),
        ("7", 1),
        ("13", 1),
        ("20", 1),
        ("45", 2),
        ("100", 2),
        ("101", 3),
        ("999", 4),
        ("1000", 2),
        ("1001", 3),
        ("2026", 4),
        ("100000", 3),
        ("1000000", 2),
    ],
)
def test_number_words(digits, expected):
    assert number_words(digits) == expected


def test_markup_is_ignored_when_counting():
    plain = "Unplug the router then wait."
    marked = (
        "## Unplug\n**the** _router_ `then` \U0001f60a [wait](https://x.example/p)."
        "\n> \n- \n---\n<b></b>"
    )
    assert spoken_words(marked) == spoken_words(plain) == 5
    assert "*" not in strip_markup("**bold** and *italic*")
    table = "| Plan | Price |\n|---|---|\n| Basic | 5 |"
    assert spoken_words(table) == 4  # Plan Price Basic five


def test_list_markers_do_not_count():
    assert spoken_words("1. Unplug it.\n2. Wait.\n- Done.") == 4


def test_sentence_split():
    text = "Dr. Evans said e.g. this works. Next one! 3.5 is fine?\nNew line\n\n- item one. two"
    got = [text[s:e].strip() for s, e in sentences(text)]
    assert got == [
        "Dr. Evans said e.g. this works.",
        "Next one!",
        "3.5 is fine?",
        "New line",
        "item one.",
        "two",
    ]


def test_seconds_follow_words_per_minute():
    text = words(50) + "."  # a 50-word sentence is long, but this only checks the seconds
    assert run(ID, text).details == {"words": 50, "seconds": 20.0, "words_per_minute": 150.0}
    fast = run(ID, text, config={"words_per_minute": 300})
    assert fast.details["seconds"] == 10.0 and fast.details["words_per_minute"] == 300.0
    slow = run(ID, text, config={"words_per_minute": 100})
    assert slow.details["seconds"] == 30.0


def test_short_turn_is_clean():
    r = run(ID, "Unplug it, wait half a minute, and plug it back in.")
    assert r.score == 1.0 and r.flags == () and r.evidence == ()
    assert r.details["seconds"] < 6


def test_long_sentence_flags_with_exact_evidence():
    long = f"{words(31)}."
    text = f"Short one. {long} Short two."
    r = run(ID, text)
    assert r.flags == ("long_sentence",)
    assert evidence_texts(r) == [long]
    assert r.evidence[0].start == text.index(long)
    assert r.score == round(1 - scoring.LONG_SENTENCE_PENALTY, 4)
    assert "short" in r.suggested_fix.lower()


def test_sentence_at_the_limit_is_fine():
    assert run(ID, f"{words(30)}.").flags == ()


def test_very_long_sentence_costs_more():
    cfg = {"max_turn_seconds": 60}  # keep the turn length out of this check
    r = run(ID, f"{words(51)}.", config=cfg)
    assert r.flags == ("very_long_sentence",)
    assert r.score == round(1 - scoring.VERY_LONG_SENTENCE_PENALTY, 4)
    assert r.score < run(ID, f"{words(31)}.", config=cfg).score


def test_sentence_limit_is_configurable():
    text = f"{words(12)}."
    assert run(ID, text).flags == ()
    assert run(ID, text, config={"max_sentence_words": 10}).flags == ("long_sentence",)


def test_digits_count_towards_sentence_length():
    # nine written numbers read as 36 words ("nine hundred ninety nine" each)
    text = ", ".join(["999"] * 9) + "."
    assert spoken_words(text) == 36
    assert run(ID, text).flags == ("long_sentence",)


def test_markup_does_not_make_a_sentence_long():
    text = "**" + words(20) + "** " + "\U0001f60a" * 30 + " `" + words(5) + "`."
    assert run(ID, text).flags == ()


def test_long_turn_penalty_and_evidence():
    sentence = "This is a perfectly ordinary spoken sentence of ten words."  # 10 words
    text = " ".join([sentence] * 9)  # 90 words = 36 s at 150 wpm
    r = run(ID, text)
    assert r.flags == ("long_turn",)
    assert r.details["seconds"] == 36.0
    assert r.score == round(1 - scoring.DURATION_PENALTY_PER_SECOND * 16, 4)
    # the span starts at the sentence where the 20 s allowance (50 words) runs out
    assert r.evidence[0].start == text.index(sentence, 5 * len(sentence) + 5)
    assert r.evidence[0].end == len(text)
    assert r.score < scoring.DEFAULT_METRIC_THRESHOLD


def test_turn_up_to_the_allowance_is_free():
    text = " ".join(["This is a perfectly ordinary spoken sentence of ten words."] * 5)
    r = run(ID, text)
    assert r.details["seconds"] == 20.0
    assert r.score == 1.0


def test_long_turn_penalty_is_capped():
    text = " ".join(["This is a perfectly ordinary spoken sentence of ten words."] * 100)
    assert run(ID, text).score == round(1 - scoring.DURATION_MAX_PENALTY, 4)


def test_long_turn_settings_are_configurable():
    text = " ".join(["This is a perfectly ordinary spoken sentence of ten words."] * 9)
    assert run(ID, text, config={"max_turn_seconds": 60}).flags == ()
    assert run(ID, text, config={"words_per_minute": 400}).flags == ()
    assert run(ID, text, config={"max_turn_seconds": 10}).score < run(ID, text).score


def test_long_turn_and_long_sentence_are_both_reported():
    text = f"{words(60)}. " + " ".join(["This is a short sentence of seven."] * 8)
    r = run(ID, text)
    assert set(r.flags) == {"very_long_sentence", "long_turn"}
    assert r.evidence[0].text.startswith("word")  # evidence is ordered by position
