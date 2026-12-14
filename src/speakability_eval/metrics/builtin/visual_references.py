"""visual_references: wording that assumes the listener can see a screen."""

from __future__ import annotations

import re

from ... import scoring
from ..base import Context, MetricResult, Turn
from ._common import Findings, RuleMetric

FIXES = {
    "see_reference": (
        "Never say 'see below', 'see the table' or similar; say the content aloud instead."
    ),
    "click_reference": (
        "Never tell the caller to click or tap; say what to do in words, or offer to do it."
    ),
    "as_shown": "Never say 'as shown' or 'as you can see'; describe the thing in words.",
    "screen_location": (
        "Never point at parts of a page or screen ('in the table', 'on your screen'); "
        "say the content aloud."
    ),
    "attachment": "Never refer to attachments; say what matters aloud and offer to send the file.",
}

_NOUNS = (
    r"table|chart|image|picture|figure|diagram|screenshot|graph|photo|illustration|"
    r"attachment|infographic|sidebar|banner|slide"
)
_SEE = re.compile(
    rf"\b(?:see|refer to|check out|look at)\s+(?:the\s+)?(?:below|above|following|attached|"
    rf"(?:fig(?:ure)?\.?|table|page|section)\s+\d+|(?:{_NOUNS})(?!\s+(?:out|skating))\b)"
    r"|\bsee here\b|\bsee (?:this|the) link\b",
    re.I,
)
_CLICK = re.compile(
    r"\b(?:click|tap)\s+(?:here|on|the|this|that|below|above|it|link|button)\b", re.I
)
_AS_SHOWN = re.compile(
    r"\bas (?:you can see|shown|pictured|illustrated|depicted)\b"
    r"|\b(?:shown|listed|pictured|illustrated|displayed)\s+(?:below|above|here)\b"
    r"|\b(?:link|button|image|picture|chart|table|diagram|screenshot|list|attachment|file)s?"
    r"\s+(?:below|above)\b",
    re.I,
)
_LOCATION = re.compile(
    rf"\b(?:in|from)\s+the\s+(?:{_NOUNS})(?!\s+(?:out|skating))\b"
    r"|\bon\s+(?:your|the)\s+screen\b|\bon-screen\b",
    re.I,
)
_ATTACHED = re.compile(
    r"\b(?:attached|enclosed)\s+(?:file|image|document|picture|photo|screenshot)", re.I
)


class VisualReferencesMetric(RuleMetric):
    id = "visual_references"
    description = "'See below', 'click here', 'in the table' and similar visual wording."

    def score(self, turn: Turn, context: Context) -> MetricResult:
        f = Findings(turn.text)
        p = scoring.VISUAL_REFERENCE_PENALTY
        f.add_matches(_SEE, "see_reference", p)
        f.add_matches(_CLICK, "click_reference", p)
        f.add_matches(_AS_SHOWN, "as_shown", p)
        f.add_matches(_LOCATION, "screen_location", p)
        f.add_matches(_ATTACHED, "attachment", p)
        return f.finish(FIXES)
