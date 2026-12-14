"""urls_and_codes: URLs, emails and long identifiers that nobody wants read aloud."""

from __future__ import annotations

import re

from ... import scoring
from ..base import Context, MetricResult, Turn
from ._common import Findings, RuleMetric

FIXES = {
    "url": "Never read out URLs; say where to find the page, or offer to send the link by text.",
    "email": (
        "Do not read email addresses unless asked; offer to send them by text or email instead."
    ),
    "code": ("Do not read long codes or IDs aloud; offer to send them by text or email instead."),
    "url_requested": "When asked for a web address, say the site name and offer to send the link.",
    "email_requested": (
        "When asked for an email address, say it slowly with 'at' and 'dot' and offer to repeat it."
    ),
    "code_requested": (
        "When asked for a code or ID, read it in groups of three or four characters and "
        "offer to repeat it."
    ),
    "url_note_down": "When the caller must note down a link, say it slowly or send it by text.",
    "email_note_down": (
        "When the caller must note down an email address, say it slowly or send it by text."
    ),
    "code_note_down": (
        "When the caller must note down a code, read it in groups of three or four characters "
        "and offer to repeat it."
    ),
}

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_URL = re.compile(r"(?:https?://|www\.)[^\s<>\"'\]]+", re.I)
_DOMAIN = re.compile(
    r"(?<![@\w.-])(?:[A-Za-z0-9-]+\.)+(?:com|org|net|io|gov|edu|co|uk|de|fr|app|dev|ai|us|ca"
    r"|info|biz)\b(?:/[^\s<>\"']*)?"
)
_TOKEN = re.compile(r"(?<![\w-])[\w-]{8,}(?<![-_])(?![\w-])", re.A)
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_NUMBER_UNIT = re.compile(r"\d+[A-Za-z]{1,3}")

_CUE = (
    r"what(?:'s|s| is| are)|give me|tell me|read|spell|repeat|send me|share|provide|need|"
    r"where (?:can|do) i find|look up|find|note|write down|forgot|lost|remind me"
)
_ASKED = {
    "url": re.compile(
        rf"(?=.*\b(?:{_CUE})\b)(?=.*\b(?:web ?site|url|link|web address|webpage|page|portal)\b)",
        re.I | re.S,
    ),
    "email": re.compile(
        rf"(?=.*\b(?:{_CUE})\b)(?=.*\b(?:e-?mail|email address|contact)\b)", re.I | re.S
    ),
    "code": re.compile(
        rf"(?=.*\b(?:{_CUE})\b)(?=.*\b(?:code|number|id|ref(?:erence)?|serial|pin|otp|"
        r"passcode|password|key|ticket|case|order|booking|confirmation|tracking|invoice|"
        r"account|voucher|coupon|promo)\b)",
        re.I | re.S,
    ),
}
_NOTE_DOWN = re.compile(
    r"write (?:it |this |that |these )?down|note (?:it |this |that |these )?down|make a note|"
    r"jot|take (?:a )?note|keep (?:it|this|that) (?:handy|safe)|you(?:'ll| will) need (?:it|this|"
    r"that|the)|save (?:it|this|that)",
    re.I,
)


def _codey(seg: str) -> bool:
    return (
        len(seg) >= 4
        and any(c.isdigit() for c in seg)
        and any(c.isalpha() for c in seg)
        and not _NUMBER_UNIT.fullmatch(seg)
    )


def is_code(token: str) -> bool:
    """Heuristic: is this token an identifier a person could not be expected to follow aloud?"""
    if len(token) < scoring.CODE_MIN_CHARS or _ISO_DATE.match(token):
        return False
    if token.isdigit():
        return len(token) >= scoring.CODE_MIN_DIGIT_RUN
    segs = re.split(r"[-_]", token)
    if all(s.isdigit() for s in segs):  # card-like 4-4-4-4, but not phone numbers or dates
        return len(segs) >= 3 and all(len(s) >= 4 for s in segs)
    if sum(c.isdigit() for c in token) < scoring.CODE_MIN_DIGITS:
        return False
    return any(_codey(s) for s in segs)


def _lenient_key(kind: str, turn: Turn, start: int, end: int) -> str:
    if _ASKED[kind].search(turn.user_text):
        return f"{kind}_requested"
    window = turn.text[max(0, start - 100) : end + 60]
    if _NOTE_DOWN.search(window):
        return f"{kind}_note_down"
    return kind


class UrlsAndCodesMetric(RuleMetric):
    id = "urls_and_codes"
    description = (
        "URLs, email addresses and long identifiers; codes the user asked for or must note "
        "down are charged less and flagged as such."
    )

    def score(self, turn: Turn, context: Context) -> MetricResult:
        text = turn.text
        f = Findings(text)

        def add(kind: str, start: int, end: int, base: float, extra: float, long_at: int) -> None:
            key = _lenient_key(kind, turn, start, end)
            penalty = base + (extra if end - start > long_at else 0.0)
            label = kind
            if key != kind:
                penalty *= scoring.LENIENT_FACTOR
                label = f"{kind} (lenient: {key.split('_', 1)[1].replace('_', ' ')})"
            f.add(start, end, key, penalty, label)

        for m in _EMAIL.finditer(text):
            add("email", m.start(), m.end(), scoring.EMAIL_PENALTY, 0.0, 10**9)
        for m in _URL.finditer(text):
            end = m.end()
            while end > m.start() and text[end - 1] in ".,;:!?)":
                end -= 1
            add(
                "url",
                m.start(),
                end,
                scoring.URL_PENALTY,
                scoring.URL_LONG_EXTRA,
                scoring.URL_LONG_CHARS,
            )
        for m in _DOMAIN.finditer(text):
            end = m.end()
            while end > m.start() and text[end - 1] in ".,;:!?)":
                end -= 1
            add(
                "url",
                m.start(),
                end,
                scoring.URL_PENALTY,
                scoring.URL_LONG_EXTRA,
                scoring.URL_LONG_CHARS,
            )
        for m in _TOKEN.finditer(text):
            if is_code(m.group()) and not f.overlaps(m.start(), m.end()):
                add(
                    "code",
                    m.start(),
                    m.end(),
                    scoring.CODE_PENALTY,
                    scoring.CODE_LONG_EXTRA,
                    scoring.CODE_LONG_CHARS,
                )
        return f.finish(FIXES)
