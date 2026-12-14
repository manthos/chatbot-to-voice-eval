"""Voice-prompt lines: counted once per turn, near-duplicates merged, most frequent first."""

import json

from speakability_eval import addendum
from speakability_eval.cli import main
from speakability_eval.config import RunConfig
from speakability_eval.runner import run_messages
from speakability_eval.schema import Message

NO_EMOJI = "Never use emoji."
NO_URLS = "Never read out URLs; say where to find the page, or offer to send the link by text."


def test_lines_are_counted_once_per_turn_and_sorted_by_frequency():
    out = addendum.voice_prompt_lines(
        [[NO_EMOJI, NO_EMOJI], [NO_URLS, NO_EMOJI], [NO_URLS], [NO_URLS]]
    )
    assert out == [{"line": NO_URLS, "turns": 3}, {"line": NO_EMOJI, "turns": 2}]


def test_near_duplicate_lines_are_merged_under_the_most_frequent_wording():
    a = "Never use emoji."
    b = "Never use emoji!"
    c = "Never use any emoji."
    out = addendum.voice_prompt_lines([[a], [a], [b], [c]])
    assert [x["line"] for x in out] == [a]
    assert out[0]["turns"] == 4  # the turns that had any of the wordings
    assert set(out[0]["similar_lines"]) == {b, c}


def test_a_merged_line_counts_each_turn_once():
    out = addendum.voice_prompt_lines([["Never use emoji.", "Never use emoji!"]])
    assert out[0]["turns"] == 1


def test_on_a_tie_the_longer_wording_is_kept():
    short, long_ = "Never use emoji.", "Never use any emoji at all."
    out = addendum.voice_prompt_lines([[short], [long_]])
    assert len(out) == 1 and out[0]["line"] == long_


def test_different_instructions_are_not_merged():
    lines = [
        "Never use bullet points; speak in connected sentences, at most three options at a time.",
        "Never use numbered lists; say 'first', 'then' and 'finally', one step per sentence.",
        "Never use tables; say the two or three most important values in a sentence.",
        NO_EMOJI,
        NO_URLS,
    ]
    out = addendum.voice_prompt_lines([[x] for x in lines])
    assert [x["line"] for x in out] == lines  # none merged, order kept for equal counts
    assert all("similar_lines" not in x for x in out)


def test_similarity_rules():
    w = addendum.line_words
    assert addendum.similar(w("Never use emoji."), w("never use EMOJI"))
    assert addendum.similar(w("Never use emoji."), w("Never use emoji or emoticons."))
    assert not addendum.similar(w("Never use emoji."), w("Never use tables."))
    assert not addendum.similar(w(""), w("Never use emoji."))
    assert addendum.split_lines("a\n\n  b \n") == ["a", "b"]
    assert addendum.split_lines(None) == []


def test_file_format_is_one_bullet_per_line(tmp_path):
    lines = [{"line": "One.", "turns": 2}, {"line": "Two.", "turns": 1}]
    path = tmp_path / "add.txt"
    addendum.write_addendum(path, lines)
    assert path.read_text(encoding="utf-8") == "- One.\n- Two.\n"
    addendum.write_addendum(path, [])
    assert path.read_text(encoding="utf-8") == ""


def messages(*answers):
    out = []
    for i, a in enumerate(answers):
        out.append(Message(f"c{i}", "user", "Question?", line_no=2 * i + 1))
        out.append(Message(f"c{i}", "assistant", a, line_no=2 * i + 2))
    return out


def test_the_run_report_uses_the_merged_lines():
    answers = [
        "Great 😊",
        "Fine 😀",
        "Visit https://example.com/some/long/page/path now",
    ]
    report = run_messages(messages(*answers), RunConfig())
    lines = report["suggested_voice_prompt"]
    assert lines[0] == {"line": NO_EMOJI, "turns": 2}
    assert any(x["line"] == NO_URLS and x["turns"] == 1 for x in lines)
    assert len({x["line"] for x in lines}) == len(lines)


def test_run_writes_the_addendum_file_even_when_the_run_fails(tmp_path, capsys):
    log = tmp_path / "log.jsonl"
    rows = [
        {"conversation_id": "c", "role": "user", "text": "Hi?"},
        {
            "conversation_id": "c",
            "role": "assistant",
            "text": "Hello 😊 see https://example.com/a/b/c/d/e/f/g",
        },
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    path = tmp_path / "add.txt"
    code = main(["run", str(log), "--addendum", str(path)])
    out = capsys.readouterr().out
    assert code == 1  # the only turn is flagged
    text = path.read_text(encoding="utf-8")
    assert text.startswith("- ") and NO_EMOJI in text and NO_URLS in text
    assert text.count("\n") == len(text.splitlines())
    assert f"Voice-prompt addendum: {path} (2 lines)" in out


def test_an_unwritable_addendum_path_is_exit_2(tmp_path, capsys):
    log = tmp_path / "log.jsonl"
    rows = [
        {"conversation_id": "c", "role": "user", "text": "Hi?"},
        {"conversation_id": "c", "role": "assistant", "text": "Hello there."},
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert main(["run", str(log), "--addendum", str(tmp_path / "nodir" / "a.txt")]) == 2
    assert "cannot write" in capsys.readouterr().err


def test_no_two_built_in_voice_prompt_lines_count_as_near_duplicates():
    import importlib
    import itertools
    import pkgutil

    import speakability_eval.metrics.builtin as builtin

    lines = set()
    for info in pkgutil.iter_modules(builtin.__path__):
        mod = importlib.import_module(f"{builtin.__name__}.{info.name}")
        fixes = getattr(mod, "FIXES", None)
        if isinstance(fixes, dict):
            lines |= {x for x in fixes.values() if isinstance(x, str)}
    assert len(lines) > 30
    for a, b in itertools.combinations(sorted(lines), 2):
        assert not addendum.similar(addendum.line_words(a), addendum.line_words(b)), (a, b)
