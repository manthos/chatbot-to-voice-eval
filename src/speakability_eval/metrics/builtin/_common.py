"""Shared helpers for the rule metrics."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import ClassVar

from ... import scoring
from ..base import Context, Metric, MetricResult, Span, Turn


@dataclass(frozen=True)
class Hit:
    span: Span
    key: str
    penalty: float


class Findings:
    """Collects non-overlapping findings in a turn and turns them into a MetricResult.

    A finding that overlaps an earlier one is dropped, so add the more specific
    patterns first (code fences before markdown, emails before URLs).
    """

    def __init__(self, text: str) -> None:
        self.text = text
        self.hits: list[Hit] = []

    def overlaps(self, start: int, end: int) -> bool:
        return any(start < h.span.end and h.span.start < end for h in self.hits)

    def add(
        self,
        start: int,
        end: int,
        key: str,
        penalty: float,
        label: str | None = None,
        allow_overlap: bool = False,
    ) -> bool:
        if end <= start or (not allow_overlap and self.overlaps(start, end)):
            return False
        span = Span(start, end, self.text[start:end], label or key)
        self.hits.append(Hit(span, key, penalty))
        return True

    def add_matches(self, pattern: re.Pattern[str], key: str, penalty: float) -> int:
        return sum(self.add(m.start(), m.end(), key, penalty) for m in pattern.finditer(self.text))

    def finish(self, fixes: dict[str, str], details: dict | None = None) -> MetricResult:
        hits = sorted(self.hits, key=lambda h: h.span.start)
        counted: dict[str, int] = {}
        charged: list[float] = []
        for h in hits:
            counted[h.key] = counted.get(h.key, 0) + 1
            if counted[h.key] <= scoring.MAX_COUNTED_PER_KEY:
                charged.append(h.penalty)
        flags = tuple(dict.fromkeys(h.key for h in hits))
        lines = list(dict.fromkeys(fixes[k] for k in flags if k in fixes))
        return MetricResult(
            score=scoring.penalty_score(charged),
            flags=flags,
            evidence=tuple(h.span for h in hits),
            suggested_fix="\n".join(lines) or None,
            details=details or {},
        )


class RuleMetric(Metric):
    """Base for deterministic metrics: assistant turns with some text only."""

    kind: ClassVar[str] = "rule"
    version: ClassVar[str] = "0.1.0"

    def applies_to(self, turn: Turn, context: Context) -> bool:
        return turn.role == "assistant" and bool(turn.text.strip())
