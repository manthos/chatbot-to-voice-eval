"""Suggested voice-prompt lines: de-duplicated, most frequent first, without near-duplicates.

Metrics hand back one or more lines per turn. A line is counted once per turn it appears in
(two metrics suggesting the same sentence for one turn count once). Lines that say almost the
same thing are merged: the wording is compared as a set of lower-case words, and two lines are
near-duplicates when one is (nearly) contained in the other and they share most of their words.
The merged line keeps the wording of the most frequent member (the longer one on a tie, since
it usually carries the example) and counts the turns that had any member. Lines with the same
count stay in the order they were first met.

A general line is also dropped when a more specific line that covers it is present. Which line
covers which is declared (`COVERED_BY`), not guessed: dropping lines because their words overlap
also removed parallel lines about different things ("email address" and "link"), so the rule
stays with pairs a person has checked. The dropped lines are listed under `covers` on the entry
that covers them.

Lines that would read as opposite orders when given together are replaced, when all are
present, by one declared line that says both consistently (`COMBINED`): "lead with the answer"
and "state the condition before the yes or no" become one line that puts the condition just
before the yes or no in the first sentence. The replaced lines are listed under `combines`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from . import scoring
from .metrics.builtin._conversation_judge import GENERAL_FORMAT_LINE
from .metrics.builtin.interruption_robustness import ANSWER_FIRST_LINE
from .metrics.builtin.interruption_robustness import FIXES as IR_FIXES
from .metrics.builtin.markup import MARKDOWN_LINE
from .paths import ensure_parent

# A general line, and the specific lines of which any one makes it unnecessary. The general
# speakability line repeats the markdown line of the markup metric, and the rule metrics already
# suggest the symbol, JSON and emoji lines for the same turns.
COVERED_BY: dict[str, tuple[str, ...]] = {GENERAL_FORMAT_LINE: (MARKDOWN_LINE,)}

# Lines that, when all are present, are replaced by one line saying both consistently. "Lead
# with the answer" alone and "state the condition before the yes or no" alone read as opposite
# orders; the combined line says where the condition goes within the first sentence.
COMBINED: dict[tuple[str, ...], str] = {
    (IR_FIXES["late_answer"], IR_FIXES["yes_no_before_condition"]): ANSWER_FIRST_LINE
}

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


def drop_covered(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove each general line of `COVERED_BY` whose covering line is also in `entries`.

    The remaining entries keep their order; the covering entry lists what it made unnecessary
    under `covers`. A general line is only dropped for a line that is itself kept."""
    present = {e["line"]: e for e in entries}
    drop: dict[str, dict[str, Any]] = {}
    for general, specific in COVERED_BY.items():
        lead = next((present[x] for x in specific if x in present and x not in COVERED_BY), None)
        if general in present and lead is not None:
            drop[general] = lead
    for general, lead in drop.items():
        lead.setdefault("covers", []).append(general)
    return [e for e in entries if e["line"] not in drop]


def combine_lines(
    turns_of: dict[str, set[int]],
) -> tuple[dict[str, set[int]], dict[str, list[str]]]:
    """Replace each group of `COMBINED` whose lines are all present by its combined line.

    The combined line counts the turns that had any of its parts and takes the place of the
    first part met, so the order of first appearance is kept. Returns the new mapping and, for
    each combined line, the parts it replaced."""
    replace: dict[str, str] = {}
    combined_from: dict[str, list[str]] = {}
    for parts, line in COMBINED.items():
        if all(p in turns_of for p in parts):
            combined_from[line] = list(parts)
            replace.update(dict.fromkeys(parts, line))
    if not replace:
        return turns_of, {}
    out: dict[str, set[int]] = {}
    for line, turns in turns_of.items():
        out.setdefault(replace.get(line, line), set()).update(turns)
    return out, combined_from


def split_lines(suggested_fix: str | None) -> list[str]:
    """The lines of one metric's `suggested_fix` (one per line), without blanks."""
    return [x.strip() for x in (suggested_fix or "").split("\n") if x.strip()]


def voice_prompt_lines(per_turn: Iterable[Iterable[str]]) -> list[dict[str, Any]]:
    """Merge the lines of every turn into `{"line", "turns"}` entries, most frequent first.

    An entry that absorbed near-duplicates also has `"similar_lines"` (the wordings that were
    merged into it), one that makes a more general line unnecessary has `"covers"`, and a
    combined line has `"combines"` (the lines it replaced)."""
    turns_of: dict[str, set[int]] = {}
    for i, lines in enumerate(per_turn):
        for line in lines:
            turns_of.setdefault(line, set()).add(i)
    turns_of, combined_from = combine_lines(turns_of)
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
        combines = [p for m in members for p in combined_from.get(m, ())]
        if combines:
            entry["combines"] = combines
        entries.append(entry)
    entries.sort(key=lambda e: -e["turns"])  # stable
    return drop_covered(entries)


def format_addendum(lines: Sequence[dict[str, Any]]) -> str:
    """The text of an addendum file: one `- line` per suggestion, most frequent first."""
    return "".join(f"- {x['line']}\n" for x in lines)


def write_addendum(path: str | Path, lines: Sequence[dict[str, Any]]) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(format_addendum(lines))
