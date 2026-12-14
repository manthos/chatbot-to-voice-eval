"""structure: tables, bullets, numbered lists and long inline enumerations."""

from __future__ import annotations

import re
import statistics

from ... import scoring
from ..base import Context, MetricResult, Turn
from ._common import Findings, RuleMetric

FIXES = {
    "table": (
        "Never use tables; say the two or three most important values in a sentence "
        "and offer to send the rest."
    ),
    "bullet_list": (
        "Never use bullet points; speak in connected sentences, at most three options at a time."
    ),
    "numbered_list": (
        "Never use numbered lists; say 'first', 'then' and 'finally', one step per sentence."
    ),
    "long_enumeration": (
        "Do not list more than four or five items in one sentence; group them or offer "
        "to go through them one by one."
    ),
    "inline_numbering": (
        "Do not number items inline like (1) (2) (3); use 'first', 'second' and 'third'."
    ),
}

_BULLET = re.compile(r"[ \t]*[-*+\u2022\u25aa\u25cf\u25e6\u2023][ \t]+\S")
_NUMBERED = re.compile(r"[ \t]*\d{1,2}[.)][ \t]+\S")
_SEPARATOR = re.compile(r"\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*")
_INLINE_NUM = re.compile(r"(?:(?<=\s)|^)\(?\d\)\s+\S", re.M)
_SENTENCE = re.compile(r"[^.!?\n]+(?:[.!?]|$)")
_SPLIT = re.compile(r",\s+|;\s*")
_LEAD = re.compile(r"^(?:and|or)\s+", re.I)


def _lines(text: str) -> list[tuple[int, int, str]]:
    out, pos = [], 0
    for raw in text.split("\n"):
        out.append((pos, pos + len(raw), raw))
        pos += len(raw) + 1
    return out


def _blocks(lines: list[tuple[int, int, str]], is_item) -> list[list[tuple[int, int, str]]]:
    """Group item lines; blank lines and indented continuations do not end a block."""
    blocks: list[list[tuple[int, int, str]]] = []
    current: list[tuple[int, int, str]] = []
    for ln in lines:
        raw = ln[2]
        if is_item(raw):
            current.append(ln)
        elif raw.strip() and not raw[:1].isspace():
            if current:
                blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks


def _list_penalty(items: int) -> float:
    return min(
        scoring.LIST_MAX_PENALTY,
        scoring.LIST_BASE_PENALTY + scoring.LIST_PER_ITEM_PENALTY * items,
    )


class StructureMetric(RuleMetric):
    id = "structure"
    description = "Tables, bullets, numbered lists and long inline enumerations."

    def score(self, turn: Turn, context: Context) -> MetricResult:
        text = turn.text
        f = Findings(text)
        lines = _lines(text)

        # Tables: consecutive lines containing a pipe, with a separator row or every line
        # starting with a pipe. One line is never a table.
        run: list[tuple[int, int, str]] = []
        for ln in [*lines, (len(text), len(text), "")]:
            if "|" in ln[2]:
                run.append(ln)
                continue
            if len(run) >= 2 and (
                any(_SEPARATOR.fullmatch(r[2]) for r in run)
                or all(r[2].lstrip().startswith("|") and r[2].count("|") >= 2 for r in run)
            ):
                f.add(run[0][0], run[-1][1], "table", scoring.TABLE_PENALTY)
            run = []

        for key, pattern in (("bullet_list", _BULLET), ("numbered_list", _NUMBERED)):
            for block in _blocks(lines, lambda raw, p=pattern: bool(p.match(raw))):
                if len(block) >= scoring.LIST_MIN_ITEMS:
                    f.add(block[0][0], block[-1][1], key, _list_penalty(len(block)))

        markers = list(_INLINE_NUM.finditer(text))
        if len(markers) >= scoring.INLINE_NUMBERING_MIN:
            for i, m in enumerate(markers):
                f.add(
                    m.start(),
                    m.end(),
                    "inline_numbering",
                    scoring.INLINE_NUMBERING_PENALTY if i == 0 else 0.0,
                )

        for m in _SENTENCE.finditer(text):
            if f.overlaps(m.start(), m.end()):
                continue
            items = [_LEAD.sub("", s.strip()) for s in _SPLIT.split(m.group())]
            items = [s for s in items if s]
            if len(items) >= scoring.ENUM_MIN_ITEMS and (
                statistics.median(len(s.split()) for s in items) <= scoring.ENUM_MAX_MEDIAN_WORDS
            ):
                start = m.start() + (len(m.group()) - len(m.group().lstrip()))
                f.add(start, m.end(), "long_enumeration", scoring.ENUM_PENALTY)
        return f.finish(FIXES)
