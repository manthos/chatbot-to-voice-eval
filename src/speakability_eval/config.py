"""Optional TOML configuration for `speakeval run`.

[run]
max_share_flagged = 0.25  # the run fails when more turns than this are flagged
worst_turns = 5
judges_decide_exit = false  # true: the exit code uses the flagged share with judges

[spoken_duration]
words_per_minute = 150    # speaking rate used to estimate seconds
max_turn_seconds = 20     # turns up to this long are not charged
max_sentence_words = 30   # longer spoken sentences are flagged

[interruption_robustness]
cut_points = ["sentence", "clause", "list_item", "first_number", "conclusion", "seconds"]
seconds = [2, 4, 6, 10]   # cut after this much estimated speech
word_boundaries = false   # also cut after every word
stop_lag_seconds = 0.8    # words still spoken after the interruption

[llm]                     # used by `--judge` (run, compare) and by `guard-check`
base_url = "http://localhost:11434/v1"   # any OpenAI-compatible chat endpoint
model = "qwen3:4b-instruct"   # a non-thinking model; plain qwen3:4b always thinks
api_key_env = "MY_API_KEY"   # NAME of an environment variable holding the key; default none
reasoning_effort = "none"    # none, minimal, low, medium, high, or "" to omit the parameter
timeout_seconds = 300     # per reply; default 300 for a local endpoint, 120 for a remote one
retries = 2               # extra attempts after the first
max_calls = 200           # requests per run, retries included; cache hits are free
cache_dir = ".speakeval-cache"   # git-ignored; "" turns the cache off
context_tokens = 4096     # the server's context window (Ollama num_ctx); sizes judge calls

[judge]                   # only used by `speakeval run --judge`
max_turns = 100           # judge at most this many turns (default: all), chosen by seed
seed = 20260101

[metrics]
enabled = ["markup", "structure"]   # default: every rule and simulation metric; with --judge
                                    # also conciseness_judge and speakability_judge

[weights]                 # per-metric weight in the turn score, default 1.0
markup = 2.0

[thresholds]              # a turn with this metric below it is flagged
urls_and_codes = 0.4      # default 0.75 (conciseness_judge: 0.5, so only rating 1 flags)
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import scoring
from .llm import LLMConfig, LLMSetupError, endpoint_host


class ConfigError(ValueError):
    pass


_SECTIONS = {
    "run": {"max_share_flagged", "worst_turns", "judges_decide_exit"},
    "judge": {"max_turns", "seed"},
    "spoken_duration": {"words_per_minute", "max_turn_seconds", "max_sentence_words"},
    "interruption_robustness": {"cut_points", "seconds", "word_boundaries", "stop_lag_seconds"},
    "llm": {
        "base_url",
        "model",
        "api_key_env",
        "reasoning_effort",
        "timeout_seconds",
        "retries",
        "max_calls",
        "cache_dir",
        "context_tokens",
    },
    "metrics": {"enabled"},
    "weights": None,
    "thresholds": None,
}


@dataclass(frozen=True)
class RunConfig:
    enabled: tuple[str, ...] | None = None  # None: every registered rule and simulation metric
    weights: dict[str, float] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)
    max_share_flagged: float = scoring.DEFAULT_MAX_SHARE_FLAGGED
    worst_turns: int = scoring.DEFAULT_WORST_TURNS
    words_per_minute: float = scoring.DEFAULT_WORDS_PER_MINUTE
    max_turn_seconds: float = scoring.DEFAULT_MAX_TURN_SECONDS
    max_sentence_words: int = scoring.DEFAULT_MAX_SENTENCE_WORDS
    cut_points: tuple[str, ...] = scoring.DEFAULT_CUT_KINDS
    cut_seconds: tuple[float, ...] = scoring.DEFAULT_CUT_SECONDS
    word_boundaries: bool = scoring.DEFAULT_WORD_BOUNDARY_CUTS
    stop_lag_seconds: float = scoring.DEFAULT_STOP_LAG_SECONDS
    llm: LLMConfig = field(default_factory=LLMConfig)
    judges_decide_exit: bool = scoring.DEFAULT_JUDGES_DECIDE_EXIT
    judge_max_turns: int | None = scoring.DEFAULT_JUDGE_MAX_TURNS  # None: judge every turn
    judge_seed: int = scoring.DEFAULT_JUDGE_SEED

    def weight(self, metric_id: str) -> float:
        return self.weights.get(metric_id, scoring.DEFAULT_WEIGHT)

    def threshold(self, metric_id: str) -> float:
        default = scoring.METRIC_THRESHOLDS.get(metric_id, scoring.DEFAULT_METRIC_THRESHOLD)
        return self.thresholds.get(metric_id, default)

    def metric_settings(self) -> dict[str, Any]:
        """Settings handed to every metric as `Context.config`."""
        return {
            "words_per_minute": self.words_per_minute,
            "max_turn_seconds": self.max_turn_seconds,
            "max_sentence_words": self.max_sentence_words,
            "interruption_robustness": self._interruption(),
        }

    def _interruption(self) -> dict[str, Any]:
        return {
            "cut_points": list(self.cut_points),
            "seconds": list(self.cut_seconds),
            "word_boundaries": self.word_boundaries,
            "stop_lag_seconds": self.stop_lag_seconds,
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "run": {
                "max_share_flagged": self.max_share_flagged,
                "worst_turns": self.worst_turns,
                "judges_decide_exit": self.judges_decide_exit,
            },
            "judge": {"max_turns": self.judge_max_turns, "seed": self.judge_seed},
            "spoken_duration": {
                "words_per_minute": self.words_per_minute,
                "max_turn_seconds": self.max_turn_seconds,
                "max_sentence_words": self.max_sentence_words,
            },
            "interruption_robustness": self._interruption(),
            "llm": self.llm.as_dict(),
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
    if "judges_decide_exit" in run:
        if not isinstance(run["judges_decide_exit"], bool):
            raise ConfigError("run.judges_decide_exit: must be true or false")
        kwargs["judges_decide_exit"] = run["judges_decide_exit"]
    judge = data.get("judge", {})
    if "max_turns" in judge:
        kwargs["judge_max_turns"] = _whole(judge["max_turns"], "judge.max_turns", 1)
    if "seed" in judge:
        kwargs["judge_seed"] = _whole(judge["seed"], "judge.seed", 0)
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
    kwargs.update(_parse_interruption(data.get("interruption_robustness", {})))
    kwargs["llm"] = _parse_llm(data.get("llm", {}))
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


def _parse_interruption(sec: dict[str, Any]) -> dict[str, Any]:
    where = "interruption_robustness"
    out: dict[str, Any] = {}
    if "cut_points" in sec:
        kinds = sec["cut_points"]
        if not isinstance(kinds, list) or not all(isinstance(k, str) for k in kinds):
            raise ConfigError(f"{where}.cut_points: must be a list of names")
        unknown = sorted(set(kinds) - set(scoring.CUT_KINDS))
        if unknown:
            raise ConfigError(
                f"{where}.cut_points: unknown {', '.join(unknown)} "
                f"(known: {', '.join(scoring.CUT_KINDS)})"
            )
        out["cut_points"] = tuple(dict.fromkeys(kinds))
    if "seconds" in sec:
        secs = sec["seconds"]
        if not isinstance(secs, list):
            raise ConfigError(f"{where}.seconds: must be a list of numbers")
        out["cut_seconds"] = tuple(sorted({_number(x, f"{where}.seconds", 0.1, 600) for x in secs}))
    if "word_boundaries" in sec:
        if not isinstance(sec["word_boundaries"], bool):
            raise ConfigError(f"{where}.word_boundaries: must be true or false")
        out["word_boundaries"] = sec["word_boundaries"]
    if "stop_lag_seconds" in sec:
        out["stop_lag_seconds"] = _number(
            sec["stop_lag_seconds"], f"{where}.stop_lag_seconds", 0, 10
        )
    return out


def _text(value: Any, where: str, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ConfigError(f"{where}: must be a non-empty string")
    return value.strip()


def _parse_llm(sec: dict[str, Any]) -> LLMConfig:
    where = "llm"
    kwargs: dict[str, Any] = {}
    if "base_url" in sec:
        kwargs["base_url"] = _text(sec["base_url"], f"{where}.base_url")
        try:
            endpoint_host(kwargs["base_url"])
        except LLMSetupError as exc:
            raise ConfigError(f"{where}.{exc}") from exc
    if "model" in sec:
        kwargs["model"] = _text(sec["model"], f"{where}.model")
    if "api_key_env" in sec:
        name = _text(sec["api_key_env"], f"{where}.api_key_env")
        if not name.isidentifier():
            raise ConfigError(
                f"{where}.api_key_env: must be the name of an environment variable, not the key"
            )
        kwargs["api_key_env"] = name
    if "reasoning_effort" in sec:
        effort = _text(sec["reasoning_effort"], f"{where}.reasoning_effort", allow_empty=True)
        if effort and effort not in scoring.LLM_REASONING_EFFORTS:
            raise ConfigError(
                f"{where}.reasoning_effort: must be one of "
                f"{', '.join(scoring.LLM_REASONING_EFFORTS)} or empty"
            )
        kwargs["reasoning_effort"] = effort
    if "timeout_seconds" in sec:
        kwargs["timeout_seconds"] = _number(sec["timeout_seconds"], f"{where}.timeout_seconds", 1)
    if "retries" in sec:
        kwargs["retries"] = _whole(sec["retries"], f"{where}.retries", 0)
    if "max_calls" in sec:
        kwargs["max_calls"] = _whole(sec["max_calls"], f"{where}.max_calls", 0)
    if "cache_dir" in sec:
        kwargs["cache_dir"] = _text(sec["cache_dir"], f"{where}.cache_dir", allow_empty=True)
    if "context_tokens" in sec:
        kwargs["context_tokens"] = _whole(sec["context_tokens"], f"{where}.context_tokens", 512)
    return LLMConfig(**kwargs)


def load_config(path: str | Path | None) -> RunConfig:
    if path is None:
        return RunConfig()
    try:
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML: {exc}") from exc
    return parse_config(data)
