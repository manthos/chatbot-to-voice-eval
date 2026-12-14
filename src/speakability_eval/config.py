"""Optional TOML configuration for `speakeval run`.

[run]
max_share_flagged = 0.25  # the run fails when more turns than this are flagged
worst_turns = 5

[spoken_duration]
words_per_minute = 150    # speaking rate used to estimate seconds
max_turn_seconds = 20     # turns up to this long are not charged
max_sentence_words = 30   # longer spoken sentences are flagged

[metrics]
enabled = ["markup", "structure"]   # default: every rule metric

[weights]                 # per-metric weight in the turn score, default 1.0
markup = 2.0

[thresholds]              # a turn with this metric below it is flagged
urls_and_codes = 0.4      # default 0.75
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import scoring


class ConfigError(ValueError):
    pass


_SECTIONS = {
    "run": {"max_share_flagged", "worst_turns"},
    "spoken_duration": {"words_per_minute", "max_turn_seconds", "max_sentence_words"},
    "metrics": {"enabled"},
    "weights": None,
    "thresholds": None,
}


@dataclass(frozen=True)
class RunConfig:
    enabled: tuple[str, ...] | None = None  # None: every registered rule metric
    weights: dict[str, float] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)
    max_share_flagged: float = scoring.DEFAULT_MAX_SHARE_FLAGGED
    worst_turns: int = scoring.DEFAULT_WORST_TURNS
    words_per_minute: float = scoring.DEFAULT_WORDS_PER_MINUTE
    max_turn_seconds: float = scoring.DEFAULT_MAX_TURN_SECONDS
    max_sentence_words: int = scoring.DEFAULT_MAX_SENTENCE_WORDS

    def weight(self, metric_id: str) -> float:
        return self.weights.get(metric_id, scoring.DEFAULT_WEIGHT)

    def threshold(self, metric_id: str) -> float:
        return self.thresholds.get(metric_id, scoring.DEFAULT_METRIC_THRESHOLD)

    def metric_settings(self) -> dict[str, Any]:
        """Settings handed to every metric as `Context.config`."""
        return {
            "words_per_minute": self.words_per_minute,
            "max_turn_seconds": self.max_turn_seconds,
            "max_sentence_words": self.max_sentence_words,
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "run": {
                "max_share_flagged": self.max_share_flagged,
                "worst_turns": self.worst_turns,
            },
            "spoken_duration": {
                "words_per_minute": self.words_per_minute,
                "max_turn_seconds": self.max_turn_seconds,
                "max_sentence_words": self.max_sentence_words,
            },
            "metrics": {"enabled": list(self.enabled) if self.enabled is not None else "all"},
            "weights": dict(self.weights),
            "thresholds": dict(self.thresholds),
        }


def _number(value: Any, where: str, lo: float, hi: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{where}: must be a number")
    if value < lo or (hi is not None and value > hi):
        bound = f"between {lo} and {hi}" if hi is not None else f"at least {lo}"
        raise ConfigError(f"{where}: must be {bound}")
    return float(value)


def _whole(value: Any, where: str, lo: int) -> int:
    n = _number(value, where, lo)
    if n != int(n):
        raise ConfigError(f"{where}: must be a whole number")
    return int(n)


def parse_config(data: dict[str, Any]) -> RunConfig:
    for section, body in data.items():
        if section not in _SECTIONS:
            raise ConfigError(f"unknown section [{section}]")
        if not isinstance(body, dict):
            raise ConfigError(f"[{section}] must be a table")
        allowed = _SECTIONS[section]
        extra = sorted(set(body) - allowed) if allowed is not None else []
        if extra:
            raise ConfigError(f"[{section}]: unknown key(s): {', '.join(extra)}")
    kwargs: dict[str, Any] = {}
    run = data.get("run", {})
    if "max_share_flagged" in run:
        kwargs["max_share_flagged"] = _number(
            run["max_share_flagged"], "run.max_share_flagged", 0, 1
        )
    if "worst_turns" in run:
        kwargs["worst_turns"] = _whole(run["worst_turns"], "run.worst_turns", 0)
    speech = data.get("spoken_duration", {})
    if "words_per_minute" in speech:
        kwargs["words_per_minute"] = _number(
            speech["words_per_minute"], "spoken_duration.words_per_minute", 40, 400
        )
    if "max_turn_seconds" in speech:
        kwargs["max_turn_seconds"] = _number(
            speech["max_turn_seconds"], "spoken_duration.max_turn_seconds", 1
        )
    if "max_sentence_words" in speech:
        kwargs["max_sentence_words"] = _whole(
            speech["max_sentence_words"], "spoken_duration.max_sentence_words", 1
        )
    enabled = data.get("metrics", {}).get("enabled")
    if enabled is not None:
        if not isinstance(enabled, list) or not all(isinstance(x, str) for x in enabled):
            raise ConfigError("metrics.enabled: must be a list of metric ids")
        if not enabled:
            raise ConfigError("metrics.enabled: must not be empty")
        kwargs["enabled"] = tuple(dict.fromkeys(enabled))
    kwargs["weights"] = {
        k: _number(v, f"weights.{k}", 0) for k, v in data.get("weights", {}).items()
    }
    kwargs["thresholds"] = {
        k: _number(v, f"thresholds.{k}", 0, 1) for k, v in data.get("thresholds", {}).items()
    }
    return RunConfig(**kwargs)


def load_config(path: str | Path | None) -> RunConfig:
    if path is None:
        return RunConfig()
    try:
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML: {exc}") from exc
    return parse_config(data)
