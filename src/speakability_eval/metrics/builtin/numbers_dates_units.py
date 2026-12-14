"""numbers_dates_units: numbers, dates and units whose written form reads badly or
ambiguously aloud (ISO dates, 05/01/2026, 10-15, 5km, 14:30, 1234567, 2.4.1, $5k).

Plain small numbers, decimals, ordinary percentages and ordinary prices such as $12.50
are never flagged. Text that `urls_and_codes` already flags (URLs, emails, identifiers)
and text inside code fences or inline code (flagged by `markup`) is skipped, so one
defect is not charged twice.
"""

from __future__ import annotations

import re

from ... import scoring
from ..base import Context, MetricResult, Turn
from ._common import Findings, RuleMetric
from .markup import _FENCE, _INLINE_CODE
from .urls_and_codes import UrlsAndCodesMetric

P = scoring.NUMBERS_PENALTIES

FIXES = {
    "iso_date": (
        "Say dates in words, for example 'January fifth, twenty twenty-six', never as 2026-01-05."
    ),
    "slash_date": (
        "Say dates in words with the month name, for example 'January fifth', "
        "never as 05/01/2026, which can be read two ways."
    ),
    "time_24h": (
        "Say times the spoken way, for example 'half past two in the afternoon', not 14:30."
    ),
    "version": "Say version numbers as 'version two point four point one', not 2.4.1.",
    "currency_shorthand": (
        "Say amounts in full, for example 'five thousand dollars', never $5k or $1.2M."
    ),
    "long_number": (
        "Say large numbers in words, for example 'two hundred fifty thousand', "
        "not a long run of digits."
    ),
    "numeric_range": "Say ranges with 'to' or 'between ... and', for example 'ten to fifteen'.",
    "unit_abbrev": "Say units in full, for example 'five kilometres', not 5km.",
}

_DASH = "-\u2013\u2014"
_ISO_DATE = re.compile(
    r"(?<![\w-])\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])"
    r"(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?(?![\w-])"
)
_SLASH_DATE = re.compile(
    r"(?<![\w./-])(?:\d{4}/\d{1,2}/\d{1,2}|\d{1,2}/\d{1,2}/(?:\d{4}|\d{2})"
    r"|\d{1,2}\.\d{1,2}\.\d{4})(?![\w/-]|\.\d)"
)
_TIME_RANGE = re.compile(rf"(?<![\w:.])\d{{1,2}}:\d{{2}}\s?[{_DASH}]\s?\d{{1,2}}:\d{{2}}(?![\w:])")
# 24-hour: hour 13-23, a leading zero, or seconds. 9:30 and 12:30 read fine and are not flagged.
_TIME_24H = re.compile(
    r"(?<![\w:.])(?:(?:1[3-9]|2[0-3]):[0-5]\d|0\d:[0-5]\d|(?:[01]?\d|2[0-3]):[0-5]\d:[0-5]\d)"
    r"(?![\w:])(?!\s?[AaPp]\.?[Mm]\b)"
)
_MILITARY = re.compile(r"(?<![\w:.,$-])(?:[01]\d|2[0-3])[0-5]\d\s?(?:hours|hrs|hr|h)\b")
_VERSION = re.compile(
    r"(?<![\w.])(?:[vV]\d+(?:\.\d+)+|\d+\.\d+\.\d+(?:\.\d+)*)(?:-[A-Za-z][A-Za-z0-9.]*)?"
    r"(?!\w)(?!\.\d)"
)
_CURRENCY = re.compile(
    r"(?<![\w.])[$\u20ac\u00a3\u00a5]\s?\d+(?:[.,]\d+)*(?:bn|mm|mn|[kKmMbB])(?!\w)"
)
_FEET_INCHES = re.compile(r"(?<![\w.])\d{1,2}'\s?\d{1,2}\"")
_NUM = r"\d+(?:[.,]\d+)*"
_UNIT_SPACED = re.compile(
    rf"(?<![\w.,-]){_NUM}\s?(?:km/h|mph|kph|km|kg|mg|ml|cm|mm|lbs?|oz|ft|hrs?|mins?|secs?|ms"
    r"|[kKMGT]B|[kMG]bps|[kMGT]?Hz|kWh?|mAh|px|rpm|psi|dpi|\u00b0\s?[CF]|\u00b0)(?!\w)"
)
# Single letters are only units when glued to the number ("5m"), never "5 m" or "1990s".
_UNIT_ATTACHED = re.compile(rf"(?<![\w.,-]){_NUM}[mglhVW](?!\w)")
_RANGE = re.compile(
    rf"(?<![\w:.,/$\u20ac\u00a3\u00a5+{_DASH}])(\d+(?:\.\d+)?)\s?[{_DASH}]\s?(\d+(?:\.\d+)?)"
    r"(?![\d:/-]|[.,]\d)"
)
_LONG_NUMBER = re.compile(
    rf"(?<![\w.,/{_DASH}])\d{{{scoring.LONG_NUMBER_MIN_DIGITS},}}(?:\.\d+)?(?!\w)(?!,\d)"
)


class NumbersDatesUnitsMetric(RuleMetric):
    id = "numbers_dates_units"
    description = (
        "Dates, times, ranges, units, long numbers, version strings and currency shorthand "
        "that read badly or ambiguously aloud."
    )

    def score(self, turn: Turn, context: Context) -> MetricResult:
        text = turn.text
        claimed = [(s.start, s.end) for s in UrlsAndCodesMetric().score(turn, context).evidence]
        claimed += [m.span() for pattern in (_FENCE, _INLINE_CODE) for m in pattern.finditer(text)]
        f = Findings(text)

        def add(m: re.Match[str], key: str) -> None:
            if any(m.start() < e and s < m.end() for s, e in claimed):
                return
            f.add(m.start(), m.end(), key, P[key])

        for pattern, key in (
            (_ISO_DATE, "iso_date"),
            (_SLASH_DATE, "slash_date"),
            (_TIME_RANGE, "numeric_range"),
            (_TIME_24H, "time_24h"),
            (_MILITARY, "time_24h"),
            (_VERSION, "version"),
            (_CURRENCY, "currency_shorthand"),
            (_FEET_INCHES, "unit_abbrev"),
            (_UNIT_SPACED, "unit_abbrev"),
            (_UNIT_ATTACHED, "unit_abbrev"),
        ):
            for m in pattern.finditer(text):
                add(m, key)
        for m in _RANGE.finditer(text):
            a, b = m.groups()
            # "555-1234": a local phone number, not a range
            if len(a) == 3 and len(b) == 4 and text[m.start() : m.end()] == f"{a}-{b}":
                continue
            add(m, "numeric_range")
        for m in _LONG_NUMBER.finditer(text):
            add(m, "long_number")
        return f.finish(FIXES)
