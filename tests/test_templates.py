import json
import re
from pathlib import Path
from string import Formatter

import pytest

from speakability_eval import templates as t
from speakability_eval.schema import group_conversations, load_log

SAMPLE = Path(__file__).parent.parent / "examples" / "sample.jsonl"


def turns():
    msgs = group_conversations(load_log(SAMPLE))["demo-1"]
    return t.group_turns(msgs)


def fields(name):
    return {f for _, f, _, _ in Formatter().parse(t.load_template(name)) if f}


def test_template_fields():
    assert fields("conciseness") == t.CONCISENESS_FIELDS
    assert fields("speakability") == t.SPEAKABILITY_FIELDS


def test_grouping():
    ts = turns()
    assert [x.turn_id for x in ts] == [0, 1]
    assert ts[0].entries[0][0] == "user"


@pytest.mark.parametrize(
    "render, names",
    [(t.render_conciseness, t.CONCISENESS_FIELDS), (t.render_speakability, t.SPEAKABILITY_FIELDS)],
)
def test_no_placeholder_left(render, names):
    out = render(turns())
    for n in names:
        assert "{" + n + "}" not in out
    assert not re.search(r"\{[a-z_]+\}", out)
    assert "{{" not in out and "}}" not in out
    assert "How do I reset my router?" in out or render is t.render_speakability


def test_inputs_present():
    c = t.render_conciseness(turns())
    assert t.NO_INTERRUPTIONS in c
    assert "- user: How do I reset my router?" in c
    s = t.render_speakability(turns())
    assert "Turn 1: About two minutes." in s
    assert "How do I reset" not in s


def test_output_shape_example_is_in_prompt():
    c = t.render_conciseness(turns())
    s = t.render_speakability(turns())
    assert '"failure_modes"' in c and '"rating"' in c
    assert '"rating": <int: 0 if ANY' in s
    # The JSON examples render as valid-looking single braces.
    assert re.search(r"^\s*\{\s*$", c, re.M)
    for mode in t.CONCISENESS_FAILURE_MODES:
        assert mode in c


def test_vendored_header_mentions_commit():
    p = Path(t.__file__).parent / "vendor" / "judge_prompts.yaml"
    assert "d91b9821ef92a782673aa76c6cbe152003a20c81" in p.read_text(encoding="utf-8")
    json.dumps(t.CONCISENESS_FAILURE_MODES)
