"""Every command that writes a file creates the missing parent folders of its output."""

import json
from pathlib import Path

import pytest

from fakes import AnswerFake
from speakability_eval import answers
from speakability_eval.cli import main

EXAMPLES = Path(__file__).parents[1] / "examples"
SAMPLE = str(EXAMPLES / "sample.jsonl")
BEFORE = str(EXAMPLES / "before.jsonl")
AFTER = str(EXAMPLES / "after.jsonl")


def deep(tmp_path, name):
    return tmp_path / "new" / "sub" / name


def test_run_creates_folders_for_out_and_addendum(tmp_path):
    out, addendum = deep(tmp_path, "run.json"), tmp_path / "other" / "x" / "addendum.txt"
    assert main(["run", SAMPLE, "--out", str(out), "--addendum", str(addendum)]) in (0, 1)
    assert json.loads(out.read_text(encoding="utf-8"))["tool"] == "speakeval"
    assert addendum.read_text(encoding="utf-8").startswith("- ")


def test_compare_creates_folders_for_out_and_addendum(tmp_path):
    out, addendum = deep(tmp_path, "cmp.json"), tmp_path / "a" / "b" / "addendum.txt"
    assert main(["compare", BEFORE, AFTER, "--out", str(out), "--addendum", str(addendum)]) == 0
    assert out.exists() and addendum.exists()


def test_export_replay_and_guard_check_create_folders(tmp_path):
    questions = deep(tmp_path, "questions.jsonl")
    assert main(["export-replay", BEFORE, "--out", str(questions)]) == 0
    assert questions.read_text(encoding="utf-8").strip()
    report = tmp_path / "g" / "h" / "guard.json"
    assert main(["guard-check", "--rules-only", "--out", str(report)]) == 0
    assert json.loads(report.read_text(encoding="utf-8"))["pairs"] > 0


def test_import_creates_folders(tmp_path):
    out = deep(tmp_path, "log.jsonl")
    assert main(["import", str(EXAMPLES / "import" / "support.csv"), "--out", str(out)]) == 0
    assert main(["validate", str(out)]) == 0


def test_replay_creates_folders_for_the_log_and_its_settings_file(tmp_path):
    questions = [answers.Question("a", ("Hi?",))]
    out = deep(tmp_path, "answers.jsonl")
    client = AnswerFake(lambda messages: "Hello.")
    result = answers.replay(
        questions, "SYS", client, out, config_fingerprint="fp", context_tokens=4096
    )
    assert result.complete
    assert out.exists() and answers.meta_path(out).exists()


def test_chart_creates_folders(tmp_path):
    pytest.importorskip("matplotlib")
    main(["compare", BEFORE, AFTER, "--out", str(tmp_path / "cmp.json")])
    image = deep(tmp_path, "chart.png")
    code = main(
        ["chart", str(tmp_path / "cmp.json"), "--out", str(image), "--answering-model", "m"]
    )
    assert code == 0 and image.read_bytes().startswith(b"\x89PNG")


def test_an_unwritable_parent_is_still_exit_2(tmp_path, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    assert main(["run", SAMPLE, "--out", str(blocker / "run.json")]) == 2
    assert "cannot write" in capsys.readouterr().err
