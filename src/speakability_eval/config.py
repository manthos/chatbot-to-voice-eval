"""Optional TOML configuration for `speakeval run`.

[run]
turn_threshold = 0.7      # a turn scoring below this is below threshold
max_share_below = 0.25    # the run fails when more turns than this are below
worst_turns = 5

[metrics]
enabled = ["markup", "structure"]   # default: every rule metric

[weights]                 # per-metric weight in the turn score, default 1.0
markup = 2.0

[thresholds]              # a turn with this metric below it is below threshold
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
    "run": {"turn_threshold", "max_share_below", "worst_turns"},
    "metrics": {"enabled"},
    "weights": None,
    "thresholds": None,
}


@dataclass(frozen=True)
class RunConfig:
    enabled: tuple[str, ...] | None = None  # None: every registered rule metric
    weights: dict[str, float] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)
    turn_threshold: float = scoring.DEFAULT_TURN_THRESHOLD
    max_share_below: float = scoring.DEFAULT_MAX_SHARE_BELOW
    worst_turns: int = scoring.DEFAULT_WORST_TURNS

    def weight(self, metric_id: str) -> float:
        return self.weights.get(metric_id, scoring.DEFAULT_WEIGHT)

    def threshold(self, metric_id: str) -> float:
        return self.thresholds.get(metric_id, scoring.DEFAULT_METRIC_THRESHOLD)

    def as_dict(self) -> dict[str, Any]:
        return {
            "run": {
                "turn_threshold": self.turn_threshold,
                "max_share_below": self.max_share_below,
                "worst_turns": self.worst_turns,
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
    if "turn_threshold" in run:
        kwargs["turn_threshold"] = _number(run["turn_threshold"], "run.turn_threshold", 0, 1)
    if "max_share_below" in run:
        kwargs["max_share_below"] = _number(run["max_share_below"], "run.max_share_below", 0, 1)
    if "worst_turns" in run:
        n = _number(run["worst_turns"], "run.worst_turns", 0)
        if n != int(n):
            raise ConfigError("run.worst_turns: must be a whole number")
        kwargs["worst_turns"] = int(n)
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
