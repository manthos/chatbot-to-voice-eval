"""Scoring constants for the rule metrics and for run aggregation.

Every number in this file was chosen by inspection of a few dozen synthetic answers,
asking "how bad does this sound when read aloud by a text-to-speech voice?". None of
them was fitted to, or validated against, human listeners. Change them here, not in the
metric modules.

A rule metric starts at 1.0 and subtracts one penalty per finding. Only the first
MAX_COUNTED_PER_KEY findings of each kind are charged, so a long answer with many emoji
is not driven to zero by repetition alone. The score never drops below 0.
"""

from __future__ import annotations

from collections.abc import Iterable

MAX_COUNTED_PER_KEY = 3

# Codes, URLs and emails that the user asked for, or that the answer says to note down,
# are charged at this fraction of the normal penalty and flagged as lenient.
LENIENT_FACTOR = 0.3

MARKUP_PENALTIES = {
    "code_fence": 0.5,
    "json": 0.4,
    "html": 0.25,
    "html_entity": 0.1,
    "heading": 0.2,
    "md_link": 0.2,
    "emphasis": 0.15,
    "inline_code": 0.15,
    "blockquote": 0.1,
    "hr": 0.1,
    "emoji": 0.15,
    "symbol": 0.1,
}

URL_PENALTY = 0.35
URL_LONG_CHARS = 40
URL_LONG_EXTRA = 0.15
EMAIL_PENALTY = 0.25
CODE_PENALTY = 0.3
CODE_LONG_CHARS = 16
CODE_LONG_EXTRA = 0.1
CODE_MIN_CHARS = 8  # shorter tokens are never treated as identifiers
CODE_MIN_DIGITS = 4  # letter+digit tokens need at least this many digits
CODE_MIN_DIGIT_RUN = 9  # a bare run of digits this long counts as an identifier

TABLE_PENALTY = 0.5
LIST_BASE_PENALTY = 0.2
LIST_PER_ITEM_PENALTY = 0.05
LIST_MAX_PENALTY = 0.5
LIST_MIN_ITEMS = 2
ENUM_PENALTY = 0.2
ENUM_MIN_ITEMS = 6  # five items read fine aloud; six or more of short items do not
ENUM_MAX_MEDIAN_WORDS = 3  # longer items are clauses, not a list
INLINE_NUMBERING_PENALTY = 0.2
INLINE_NUMBERING_MIN = 3  # "(1) ... (2) ... (3) ..."

VISUAL_REFERENCE_PENALTY = 0.3

RICH_ELEMENT_PENALTY = 0.3
RICH_TEXT_PENALTIES = {
    "text_image": 0.3,
    "text_link": 0.2,
    "html_ui": 0.3,
    "bracket_buttons": 0.2,
    "citation_marker": 0.1,
}

# Run level.
DEFAULT_WEIGHT = 1.0
DEFAULT_TURN_THRESHOLD = 0.7  # a turn scoring below this is "below threshold"
# A single metric below this also marks the turn: one URL, list, table or code fence does.
DEFAULT_METRIC_THRESHOLD = 0.75
DEFAULT_MAX_SHARE_BELOW = 0.25  # the run fails when more turns than this are below
DEFAULT_WORST_TURNS = 5
LOWER_PERCENTILES = (10, 25)

DISCLAIMER = "Scores are diagnostic and not validated against human listeners."


def penalty_score(penalties: Iterable[float]) -> float:
    """1 minus the summed penalties, clamped to 0..1 and rounded."""
    return round(min(1.0, max(0.0, 1.0 - sum(penalties))), 4)
