import pytest

from speakability_eval import scoring
from speakability_eval.config import ConfigError, RunConfig, load_config, parse_config


def test_defaults():
    c = load_config(None)
    assert c == RunConfig()
    assert c.max_share_flagged == scoring.DEFAULT_MAX_SHARE_FLAGGED
    assert c.words_per_minute == 150 and c.max_sentence_words == 30
    assert c.weight("markup") == 1.0
    assert c.threshold("markup") == scoring.DEFAULT_METRIC_THRESHOLD
    assert c.enabled is None


def test_full_file(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text(
        "[run]\nmax_share_flagged = 0.1\nworst_turns = 2\n"
        "[spoken_duration]\nwords_per_minute = 180\nmax_turn_seconds = 15\n"
        "max_sentence_words = 25\n"
        '[metrics]\nenabled = ["markup", "structure"]\n'
        "[weights]\nmarkup = 2\n[thresholds]\nstructure = 0.4\n",
        encoding="utf-8",
    )
    c = load_config(f)
    assert (c.max_share_flagged, c.worst_turns) == (0.1, 2)
    assert c.metric_settings() == {
        "words_per_minute": 180.0,
        "max_turn_seconds": 15.0,
        "max_sentence_words": 25,
        "interruption_robustness": {
            "cut_points": list(scoring.DEFAULT_CUT_KINDS),
            "seconds": list(scoring.DEFAULT_CUT_SECONDS),
            "word_boundaries": False,
            "stop_lag_seconds": scoring.DEFAULT_STOP_LAG_SECONDS,
        },
    }
    assert c.enabled == ("markup", "structure")
    assert c.weight("markup") == 2.0 and c.weight("structure") == 1.0
    assert c.threshold("structure") == 0.4


@pytest.mark.parametrize(
    "data",
    [
        {"nope": {}},
        {"run": {"turn_threshold": 0.5}},  # removed: flagging no longer uses a turn threshold
        {"run": {"max_share_below": 0.5}},  # renamed to max_share_flagged
        {"run": {"max_share_flagged": 1.5}},
        {"run": {"max_share_flagged": True}},
        {"spoken_duration": {"words_per_minute": 0}},
        {"spoken_duration": {"words_per_minute": 1000}},
        {"spoken_duration": {"max_turn_seconds": 0}},
        {"spoken_duration": {"max_sentence_words": 2.5}},
        {"spoken_duration": {"wpm": 150}},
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


def test_example_configs_load():
    from pathlib import Path

    from speakability_eval.config import load_config

    examples = Path(__file__).parents[1] / "examples"
    load_config(str(examples / "run.toml"))
    judge = load_config(str(examples / "judge.toml"))
    assert judge.llm.context_tokens == 16384
