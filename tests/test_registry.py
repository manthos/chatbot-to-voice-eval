import pytest

from speakability_eval.metrics import (
    Context,
    Metric,
    MetricRegistry,
    MetricResult,
    RegistryError,
    Turn,
    default_registry,
)


class DummyMetric(Metric):
    id = "dummy_length"
    version = "0.0.1"
    kind = "rule"
    description = "Test-only: penalises long text."

    def applies_to(self, turn, context):
        return bool(turn.text)

    def score(self, turn, context):
        return MetricResult(score=0.0 if len(turn.text) > 10 else 1.0, flags=("long",))


TURN = Turn("c", 0, "short")
CTX = Context()


def test_register_and_score():
    reg = MetricRegistry()
    reg.register(DummyMetric)
    m = reg.get("dummy_length")
    assert m.applies_to(TURN, CTX)
    assert m.score(TURN, CTX).score == 1.0
    assert reg.ids() == ["dummy_length"]


def test_duplicate_and_unknown():
    reg = MetricRegistry()
    reg.register(DummyMetric)
    with pytest.raises(RegistryError):
        reg.register(DummyMetric)
    with pytest.raises(RegistryError):
        reg.get("nope")


def test_bad_kind():
    class Bad(DummyMetric):
        id = "bad"
        kind = "other"

    with pytest.raises(RegistryError):
        MetricRegistry().register(Bad)


def test_score_range():
    with pytest.raises(ValueError):
        MetricResult(score=1.5)


def test_builtins_are_the_rule_simulation_and_judge_metrics():
    reg = default_registry()
    assert reg.ids() == [
        "conciseness_judge",
        "interruption_robustness",
        "markup",
        "numbers_dates_units",
        "rich_elements",
        "speakability_judge",
        "spoken_duration",
        "structure",
        "urls_and_codes",
        "visual_references",
    ]
    kinds = {i: reg.get(i).kind for i in reg.ids()}
    assert kinds.pop("interruption_robustness") == "simulation"
    assert kinds.pop("conciseness_judge") == kinds.pop("speakability_judge") == "judge"
    assert set(kinds.values()) == {"rule"}


def test_load_directory(tmp_path):
    (tmp_path / "mine.py").write_text(
        "from speakability_eval.metrics import Metric, MetricResult\n"
        "class Mine(Metric):\n"
        "    id='mine'; version='1'; kind='rule'; description='d'\n"
        "    def score(self, turn, context):\n"
        "        return MetricResult(1.0)\n",
        encoding="utf-8",
    )
    reg = default_registry(user_dir=tmp_path)
    assert "mine" in reg
    with pytest.raises(RegistryError):
        MetricRegistry().load_directory(tmp_path / "missing")


def test_entry_points(monkeypatch):
    from importlib import metadata

    class EP:
        def load(self):
            return DummyMetric

    monkeypatch.setattr(metadata, "entry_points", lambda group: [EP()])
    reg = MetricRegistry()
    reg.load_entry_points()
    assert "dummy_length" in reg
