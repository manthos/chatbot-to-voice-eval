"""spoken_duration: how long a turn takes to say, and sentences too long to follow by ear.

Seconds are estimated as spoken words divided by words per minute. Markup is ignored when
counting. Digits and symbols count as the words they would be read as, by approximation:
"2026" is four words ("two thousand twenty six"), "%" is one, "." and "," are none, and
a URL counts its letter groups, digit groups and slashes. Real text-to-speech engines differ.
"""

from __future__ import annotations

import re

from ... import scoring
from ..base import Context, MetricResult, Turn
from ._common import Findings, RuleMetric
from .markup import _EMOJI, _HTML

FIXES = {
    "long_turn": "Keep spoken answers short: give the key point first, then offer more detail.",
    "long_sentence": "Keep each spoken sentence short; split long ones into two or three.",
    "very_long_sentence": "Keep each spoken sentence short; split long ones into two or three.",
}

_LIST_MARK = re.compile(r"[ \t]*(?:[-*+•▪●◦‣]|\d{1,2}[.)])[ \t]+")
_BOUNDARY = re.compile(r"[.!?]+(?=\s|$)")
_ABBREVIATIONS = {"e.g", "i.e", "vs", "mr", "mrs", "ms", "dr", "approx"}
_LAST_WORD = re.compile(r"[\w.]+$")
_TOKEN = re.compile(
    r"\d+(?:,\d{3})*(?:\.\d+)?|[^\W\d_]+(?:['’][^\W\d_]+)*|"
    + "["
    + re.escape("".join(scoring.SYMBOL_SPOKEN_WORDS))
    + "]"
)
_STRIP = [
    (re.compile(r"```\w*"), " "),
    (re.compile(r"!?\[([^\]\n]*)\]\([^)\s]*(?:\s+\"[^\"]*\")?\)"), r"\1"),
    (re.compile(r"&(?:[a-z]+|#\d+|#x[0-9a-fA-F]+);"), " "),
    (re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+"), ""),
    (re.compile(r"(?m)^[ \t]*>[ \t]*"), ""),
    (re.compile(r"(?m)^[ \t]*(?:[-*+\u2022\u25aa\u25cf\u25e6\u2023]|\d{1,2}[.)])[ \t]+"), ""),
    (re.compile(r"(?m)^[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*$"), " "),
    (re.compile(r"(?m)^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$"), " "),
    (re.compile(r"\*+|~~|`|\|"), " "),
    (re.compile(r"(?<!\w)_+|_+(?!\w)"), " "),
]

_UNDER_TWENTY = 20


def _int_words(n: int) -> int:
    """Number of words in the English reading of a non-negative integer below 10**12."""
    if n < _UNDER_TWENTY:
        return 1
    if n < 100:
        return 1 if n % 10 == 0 else 2
    if n < 1000:
        return 2 + (_int_words(n % 100) if n % 100 else 0)
    for scale in (10**9, 10**6, 10**3):
        if n >= scale:
            rest = n % scale
            return _int_words(n // scale) + 1 + (_int_words(rest) if rest else 0)
    raise AssertionError("unreachable")


def number_words(token: str) -> int:
    """Approximate words used to read a digit string such as '1,234' or '3.14'."""
    whole, _, frac = token.replace(",", "").partition(".")
    if len(whole) > 1 and whole.startswith("0") or len(whole) > scoring.MAX_SPOKEN_NUMBER_DIGITS:
        n = len(whole)  # a leading zero or a very long run is read digit by digit
    else:
        n = _int_words(int(whole))
    return n + (1 + len(frac) if frac else 0)


def strip_markup(text: str) -> str:
    text = _HTML.sub(" ", text)
    text = _EMOJI.sub(" ", text)
    for pattern, repl in _STRIP:
        text = pattern.sub(repl, text)
    return text


def _blank(chars: list[str], start: int, end: int) -> None:
    for i in range(start, end):
        if chars[i] != "\n":
            chars[i] = " "


def mask_markup(text: str) -> str:
    """`text` with markup replaced by spaces, keeping every offset (and newline) in place."""
    for pattern in (_HTML, _EMOJI):
        chars = list(text)
        for m in pattern.finditer(text):
            _blank(chars, m.start(), m.end())
        text = "".join(chars)
    for pattern, repl in _STRIP:
        chars = list(text)
        for m in pattern.finditer(text):
            if repl == r"\1":  # keep the link text, blank the brackets and target
                _blank(chars, m.start(), m.start(1))
                _blank(chars, m.end(1), m.end())
            else:
                _blank(chars, m.start(), m.end())
        text = "".join(chars)
    return text


def _token_words(tok: str) -> int:
    if tok[0].isdigit():
        return number_words(tok)
    return scoring.SYMBOL_SPOKEN_WORDS.get(tok, 1)


def spoken_units(text: str) -> list[tuple[int, int, int]]:
    """(start, end, spoken words) of each spoken token, as offsets into `text`."""
    return [
        (m.start(), m.end(), _token_words(m.group())) for m in _TOKEN.finditer(mask_markup(text))
    ]


def spoken_words(text: str) -> int:
    """Estimated spoken words in `text`, ignoring markup."""
    return sum(w for _, _, w in spoken_units(text))


def sentences(text: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence; every line, list item and table row starts a new one."""
    out: list[tuple[int, int]] = []
    pos = 0
    for line in text.split("\n"):
        line_start, line_end = pos, pos + len(line)
        pos = line_end + 1
        mark = _LIST_MARK.match(line)
        start = line_start + (mark.end() if mark else 0)
        for b in _BOUNDARY.finditer(text, start, line_end):
            last = _LAST_WORD.search(text[start : b.start()].lower())
            if b.group() == "." and last and last.group() in _ABBREVIATIONS:
                continue
            out.append((start, b.end()))
            start = b.end()
        out.append((start, line_end))
    return [(s, e) for s, e in out if text[s:e].strip()]


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


class SpokenDurationMetric(RuleMetric):
    id = "spoken_duration"
    description = (
        "Estimated seconds to speak the turn at a configurable words per minute, and "
        "sentences too long to follow by ear."
    )

    def score(self, turn: Turn, context: Context) -> MetricResult:
        text = turn.text
        cfg = context.config
        wpm = float(cfg.get("words_per_minute", scoring.DEFAULT_WORDS_PER_MINUTE))
        free_seconds = float(cfg.get("max_turn_seconds", scoring.DEFAULT_MAX_TURN_SECONDS))
        max_words = int(cfg.get("max_sentence_words", scoring.DEFAULT_MAX_SENTENCE_WORDS))
        free_words = free_seconds * wpm / 60

        f = Findings(text)
        total = 0
        over_at: int | None = None  # where the cumulative words first pass the free allowance
        for start, end in sentences(text):
            words = spoken_words(text[start:end])
            start, end = _trim(text, start, end)
            if over_at is None and total + words > free_words:
                over_at = start
            total += words
            if words > max_words + scoring.VERY_LONG_SENTENCE_EXTRA_WORDS:
                f.add(start, end, "very_long_sentence", scoring.VERY_LONG_SENTENCE_PENALTY)
            elif words > max_words:
                f.add(start, end, "long_sentence", scoring.LONG_SENTENCE_PENALTY)

        seconds = total / wpm * 60
        if over_at is not None and seconds > free_seconds:
            penalty = min(
                scoring.DURATION_MAX_PENALTY,
                scoring.DURATION_PENALTY_PER_SECOND * (seconds - free_seconds),
            )
            f.add(over_at, len(text.rstrip()), "long_turn", penalty, allow_overlap=True)
        details = {"words": total, "seconds": round(seconds, 2), "words_per_minute": wpm}
        return f.finish(FIXES, details)
