import pytest

from speakability_eval import scoring
from speakability_eval.config import ConfigError, RunConfig, load_config, parse_config


def test_defaults():
    c = load_config(None)
    assert c == RunConfig()
    assert c.turn_threshold == scoring.DEFAULT_TURN_THRESHOLD
    assert c.weight("markup") == 1.0
    assert c.threshold("markup") == scoring.DEFAULT_METRIC_THRESHOLD
    assert c.enabled is None


def test_full_file(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text(
        "[run]\nturn_threshold = 0.6\nmax_share_below = 0.1\nworst_turns = 2\n"
        '[metrics]\nenabled = ["markup", "structure"]\n'
        "[weights]\nmarkup = 2\n[thresholds]\nstructure = 0.4\n",
        encoding="utf-8",
    )
    c = load_config(f)
    assert (c.turn_threshold, c.max_share_below, c.worst_turns) == (0.6, 0.1, 2)
    assert c.enabled == ("markup", "structure")
    assert c.weight("markup") == 2.0 and c.weight("structure") == 1.0
    assert c.threshold("structure") == 0.4


@pytest.mark.parametrize(
    "data",
    [
        {"nope": {}},
        {"run": {"turn_treshold": 0.5}},
        {"run": {"turn_threshold": 1.5}},
        {"run": {"turn_threshold": True}},
        {"run": {"worst_turns": 1.5}},
        {"metrics": {"enabled": []}},
        {"metrics": {"enabled": "markup"}},
        {"weights": {"markup": -1}},
        {"thresholds": {"markup": 2}},
        {"run": 3},
    ],
)
def test_bad_config(data):
    with pytest.raises(ConfigError):
        parse_config(data)


def test_bad_toml(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text("[run\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_config(f)
