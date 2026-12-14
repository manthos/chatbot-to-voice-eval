import pytest

from helpers import evidence_texts, run


@pytest.mark.parametrize(
    ("text", "flag", "span"),
    [
        ("Here:\n```python\nprint(1)\n```\nDone.", "code_fence", "```python\nprint(1)\n```"),
        (
            'The result is {"name": "Ann", "ids": [1, 2]} today.',
            "json",
            '{"name": "Ann", "ids": [1, 2]}',
        ),
        ("Press <b>Start</b> now.", "html", "<b>"),
        ("Fish &amp; chips", "html_entity", "&amp;"),
        ("## Options\nPick one.", "heading", "## Options"),
        ("This is **very** important.", "emphasis", "**very**"),
        ("This is *really* important.", "emphasis", "*really*"),
        ("This is _really_ important.", "emphasis", "_really_"),
        ("Run `ls -l` first.", "inline_code", "`ls -l`"),
        ("Read [the guide](help) first.", "md_link", "[the guide](help)"),
        ("> quoted text", "blockquote", "> quoted text"),
        ("Done 😊 thanks", "emoji", "😊"),
        ("Great job 👍🏽!", "emoji", "👍🏽"),
        ("Go left → then right", "symbol", "→"),
        ("If a >= b then c", "symbol", ">="),
        ("It takes ~5 minutes", "symbol", "~"),
    ],
)
def test_positive(text, flag, span):
    r = run("markup", text)
    assert flag in r.flags
    assert span in evidence_texts(r)
    assert r.score < 1.0
    assert r.suggested_fix


@pytest.mark.parametrize(
    "text",
    [
        "I see what you mean, and 3*4*5 is sixty.",
        "The value is 5 * 3 minus 2 * 1.",
        "Use my_var_name for that.",
        "If x < 5 and y > 3 then stop.",
        "I love you <3",
        "Fill in the <name> field.",
        "It costs $5 & up, 50% off, 20° outside, 3 × 4 is 12.",
        "Wait... what? Really: yes - no; maybe (or not).",
        "Call 555-123-4567 today, it's the #1 choice.",
        "Plain sentences read well. They have commas, and periods.",
    ],
)
def test_false_positive_traps(text):
    r = run("markup", text)
    assert r.score == 1.0, r
    assert r.flags == ()
    assert r.suggested_fix is None


def test_nested_markdown_inside_fence_is_one_finding():
    r = run("markup", "```\n**bold** and `x`\n```")
    assert r.flags == ("code_fence",)
    assert len(r.evidence) == 1


def test_unclosed_fence_runs_to_end():
    text = "Try this:\n```\nls -l"
    r = run("markup", text)
    assert evidence_texts(r) == ["```\nls -l"]


def test_repetition_is_capped():
    many = run("markup", "😊 " * 10)
    three = run("markup", "😊 " * 3)
    assert many.score == three.score
    assert len(many.evidence) == 10


def test_multiple_defects_lower_the_score():
    one = run("markup", "Hi **there**.")
    two = run("markup", "Hi **there** 😊.")
    assert two.score < one.score < 1.0
    assert two.suggested_fix.count("\n") == 1


def test_applies_to_assistant_text_only():
    from helpers import METRICS, make_turn
    from speakability_eval.metrics.base import Context, Turn

    m = METRICS["markup"]
    assert m.applies_to(make_turn("hello"), Context())
    assert not m.applies_to(make_turn("   "), Context())
    assert not m.applies_to(Turn("c", 0, "hello", role="user"), Context())
