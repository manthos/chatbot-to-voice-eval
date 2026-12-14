import json
from pathlib import Path

import pytest

from speakability_eval.cli import main
from speakability_eval.schema import LogValidationError, group_conversations, load_log, parse_line

SAMPLE = Path(__file__).parent.parent / "examples" / "sample.jsonl"


def line(**kw):
    base = {"conversation_id": "c", "role": "user", "text": "hi"}
    base.update(kw)
    return json.dumps(base)


def test_sample_loads():
    msgs = load_log(SAMPLE)
    assert len(group_conversations(msgs)) == 2
    assert msgs[1].elements[0]["type"] == "list"


def test_optional_fields():
    m = parse_line(line(timestamp="t", language="en", elements=[{"type": "table"}]), 1)
    assert (m.timestamp, m.language, m.elements) == ("t", "en", [{"type": "table"}])


@pytest.mark.parametrize(
    "raw, fragment",
    [
        ("{not json", "invalid JSON"),
        ("[1]", "JSON object"),
        (json.dumps({"role": "user", "text": "x"}), "conversation_id"),
        (line(role="system"), "'role'"),
        (line(text=3), "'text'"),
        (line(conversation_id=" "), "empty"),
        (line(extra=1), "unknown field"),
        (line(elements="x"), "'elements'"),
        (line(elements=[{"kind": "x"}]), "elements[0]"),
        (line(language=5), "'language'"),
    ],
)
def test_invalid_lines(raw, fragment):
    with pytest.raises(LogValidationError) as ei:
        parse_line(raw, 7)
    assert str(ei.value).startswith("line 7:")
    assert fragment in str(ei.value)


def test_error_reports_real_line_number(tmp_path):
    p = tmp_path / "log.jsonl"
    p.write_text(line() + "\n\n" + "oops\n", encoding="utf-8")
    with pytest.raises(LogValidationError) as ei:
        load_log(p)
    assert ei.value.line_no == 3


def test_cli_validate(capsys, tmp_path):
    assert main(["validate", str(SAMPLE)]) == 0
    bad = tmp_path / "bad.jsonl"
    bad.write_text("nope\n", encoding="utf-8")
    assert main(["validate", str(bad)]) == 1
    assert "line 1" in capsys.readouterr().err
    # `compare` is built: a log against itself pairs every turn and finds nothing changed
    assert main(["compare", str(SAMPLE), str(SAMPLE)]) == 0
