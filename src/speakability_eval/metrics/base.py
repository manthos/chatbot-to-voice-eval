"""Metric plugin interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

KINDS = ("rule", "judge", "simulation")


@dataclass(frozen=True)
class Turn:
    """One assistant turn under evaluation."""

    conversation_id: str
    turn_id: int
    text: str
    language: str | None = None
    elements: tuple[dict[str, Any], ...] = ()
    role: str = "assistant"
    user_text: str = ""  # the user message(s) immediately before this turn
    # (start, end) offsets into `text` of each merged assistant message, and the
    # 1-based source line each one came from; both are aligned with each other.
    message_spans: tuple[tuple[int, int], ...] = ()
    line_numbers: tuple[int, ...] = ()


@dataclass(frozen=True)
class Context:
    """What a metric may see besides the turn itself."""

    turns: tuple[Turn, ...] = ()  # all assistant turns of the conversation
    user_texts: tuple[str, ...] = ()  # aligned with `turns`
    config: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str
    label: str = ""


@dataclass(frozen=True)
class MetricResult:
    score: float  # 0..1, 1 is best
    flags: tuple[str, ...] = ()
    evidence: tuple[Span, ...] = ()
    suggested_fix: str | None = None
    details: dict[str, Any] = field(default_factory=dict)  # JSON-serialisable extra numbers

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"score must be within 0..1, got {self.score}")


class Metric(ABC):
    id: ClassVar[str]
    version: ClassVar[str]
    kind: ClassVar[str]
    description: ClassVar[str]

    def applies_to(self, turn: Turn, context: Context) -> bool:
        return True

    @abstractmethod
    def score(self, turn: Turn, context: Context) -> MetricResult: ...
