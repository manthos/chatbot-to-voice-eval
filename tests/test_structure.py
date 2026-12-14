import pytest

from helpers import evidence_texts, run

TABLE = "| Plan | Price |\n|---|---|\n| Basic | 5 |\n| Pro | 9 |"


def test_table():
    text = f"Here are the plans:\n{TABLE}\nPick one."
    r = run("structure", text)
    assert r.flags == ("table",)
    assert evidence_texts(r) == [TABLE]
    assert r.score == 0.5


def test_table_without_outer_pipes_needs_separator():
    r = run("structure", "Plan | Price\n--- | ---\nBasic | 5")
    assert r.flags == ("table",)


@pytest.mark.parametrize(
    ("text", "flag", "span"),
    [
        ("Options:\n- red\n- green\n- blue", "bullet_list", "- red\n- green\n- blue"),
        ("Options:\n* red\n* green", "bullet_list", "* red\n* green"),
        ("Options:\n• red\n• green", "bullet_list", "• red\n• green"),
        (
            "Steps:\n1. Unplug.\n2. Wait.\n3. Plug in.",
            "numbered_list",
            "1. Unplug.\n2. Wait.\n3. Plug in.",
        ),
        ("Steps:\n1) Unplug\n2) Wait", "numbered_list", "1) Unplug\n2) Wait"),
    ],
)
def test_lists(text, flag, span):
    r = run("structure", text)
    assert r.flags == (flag,)
    assert evidence_texts(r) == [span]


def test_longer_list_costs_more_up_to_a_cap():
    two = run("structure", "- a\n- b")
    five = run("structure", "\n".join(f"- item {i}" for i in range(5)))
    twenty = run("structure", "\n".join(f"- item {i}" for i in range(20)))
    assert five.score < two.score < 1.0
    assert twenty.score == 0.5


def test_long_inline_enumeration():
    text = "We stock apples, pears, plums, grapes, figs, limes and kiwis."
    r = run("structure", text)
    assert r.flags == ("long_enumeration",)
    assert evidence_texts(r) == [text]


def test_inline_numbering():
    r = run("structure", "Do (1) unplug it, (2) wait, and (3) plug it in.")
    assert r.flags == ("inline_numbering",)
    assert len(r.evidence) == 3
    assert r.score == 0.8


@pytest.mark.parametrize(
    "text",
    [
        "We stock apples, pears, plums, grapes and figs.",  # five items is fine aloud
        "The total is 1,000,000 dollars, which is a lot.",
        "When you arrive, check in at the desk, and then, if the line is long, take a seat "
        "near the window, because it can take a while, and nobody minds, honestly.",
        "First, unplug the router. Then wait thirty seconds. Finally, plug it back in.",
        "I scored 5-3 and that is -5 degrees, not - 5.",
        "One option is a single dash\n- like this",  # one bullet is not a list
        "It was 2026. Then 2027.",
        "Say 1. then 2. in turn",
        "A | B in logic is or.",
    ],
)
def test_false_positive_traps(text):
    r = run("structure", text)
    assert r.score == 1.0, r
    assert r.flags == ()


def test_list_items_are_not_also_counted_as_enumeration():
    text = "- apples, pears, plums, grapes, figs, limes, kiwis\n- other"
    r = run("structure", text)
    assert r.flags == ("bullet_list",)
