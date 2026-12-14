"""Suggested voice-prompt lines: de-duplicated, most frequent first, without near-duplicates.

Metrics hand back one or more lines per turn. A line is counted once per turn it appears in
(two metrics suggesting the same sentence for one turn count once). Lines that say almost the
same thing are merged: the wording is compared as a set of lower-case words, and two lines are
near-duplicates when one is (nearly) contained in the other and they share most of their words.
The merged line keeps the wording of the most frequent member (the longer one on a tie, since
it usually carries the example) and counts the turns that had any member. Lines with the same
count stay in the order they were first met.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from . import scoring

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def line_words(line: str) -> frozenset[str]:
    return frozenset(_WORD.findall(line.lower().replace("’", "'")))


def similar(a: frozenset[str], b: frozenset[str]) -> bool:
    """Near-duplicate: exact same words, or a high overlap that mostly covers the shorter line."""
    if not a or not b:
        return a == b
    common = len(a & b)
    jaccard = common / len(a | b)
    overlap = common / min(len(a), len(b))
    return jaccard >= scoring.ADDENDUM_JACCARD or (
        overlap >= scoring.ADDENDUM_OVERLAP and jaccard >= scoring.ADDENDUM_OVERLAP_JACCARD
    )


def split_lines(suggested_fix: str | None) -> list[str]:
    """The lines of one metric's `suggested_fix` (one per line), without blanks."""
    return [x.strip() for x in (suggested_fix or "").split("\n") if x.strip()]


def voice_prompt_lines(per_turn: Iterable[Iterable[str]]) -> list[dict[str, Any]]:
    """Merge the lines of every turn into `{"line", "turns"}` entries, most frequent first.

    An entry that absorbed near-duplicates also has `"similar_lines"` (the wordings that were
    merged into it)."""
    turns_of: dict[str, set[int]] = {}
    for i, lines in enumerate(per_turn):
        for line in lines:
            turns_of.setdefault(line, set()).add(i)
    # Strongest line first (ties keep the order they were first seen in); each line joins the
    # first cluster whose leading line it resembles.
    order = sorted(turns_of, key=lambda x: -len(turns_of[x]))
    clusters: list[list[str]] = []
    for line in order:
        words = line_words(line)
        for members in clusters:
            if similar(words, line_words(members[0])):
                members.append(line)
                break
        else:
            clusters.append([line])
    entries: list[dict[str, Any]] = []
    for members in clusters:
        turns = set().union(*(turns_of[m] for m in members))
        # the wording of the most frequent member; the longer one on a tie (it carries the example)
        rep = max(members, key=lambda m: (len(turns_of[m]), len(m)))
        entry: dict[str, Any] = {"line": rep, "turns": len(turns)}
        others = [m for m in members if m != rep]
        if others:
            entry["similar_lines"] = others
        entries.append(entry)
    entries.sort(key=lambda e: -e["turns"])  # stable
    return entries


def format_addendum(lines: Sequence[dict[str, Any]]) -> str:
    """The text of an addendum file: one `- line` per suggestion, most frequent first."""
    return "".join(f"- {x['line']}\n" for x in lines)


def write_addendum(path: str | Path, lines: Sequence[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(format_addendum(lines))
