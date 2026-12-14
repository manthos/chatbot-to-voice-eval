"""rich_elements: cards, buttons, links and images that have no spoken equivalent."""

from __future__ import annotations

import re

from ... import scoring
from ..base import Context, MetricResult, Turn
from ._common import Findings, RuleMetric

# `list` and `table` elements are deliberately not scored here; the structure metric
# reads the text instead.
ELEMENT_TYPES = frozenset(
    {
        "card", "button", "link", "image", "carousel", "quick_reply", "chip", "suggestion",
        "form", "map", "video", "chart", "widget", "attachment", "file",
    }
)  # fmt: skip
_LABEL_KEYS = ("label", "title", "text", "name", "caption", "alt")

FIXES = {
    "element": (
        "Never rely on cards, buttons, images or links; say the key content aloud and "
        "offer to send anything the caller must see."
    ),
    "text_image": "Never include images; describe what matters in words.",
    "text_link": "Never rely on links; say what the page offers and offer to send the link.",
    "html_ui": "Never emit buttons, links or images; say the content aloud.",
    "bracket_buttons": "Never offer [button] choices; ask the question and say the options aloud.",
    "citation_marker": "Do not use citation markers like [1]; name the source in words if needed.",
}

_IMAGE = re.compile(r"!\[[^\]\n]*\]\([^)\s]+(?:\s+\"[^\"]*\")?\)")
_LINK = re.compile(r"(?<!!)\[[^\]\n]+\]\([^)\s]+(?:\s+\"[^\"]*\")?\)")
_HTML_UI = re.compile(r"</?(?:a|button|img|iframe|video|select|input)\b[^<>]*>", re.I)
_BRACKETS = re.compile(r"(?:\[\s*[A-Za-z][A-Za-z ']{0,24}\]\s*){2,}|\[\[[^\]\n]+\]\]")
_CITATION = re.compile(r"\[\d{1,3}\]")


def _label(el: dict) -> str:
    for key in _LABEL_KEYS:
        v = el.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


class RichElementsMetric(RuleMetric):
    id = "rich_elements"
    description = "Cards, buttons, links and images in `elements` or in the text."

    def applies_to(self, turn: Turn, context: Context) -> bool:
        return turn.role == "assistant" and (bool(turn.text.strip()) or bool(turn.elements))

    def score(self, turn: Turn, context: Context) -> MetricResult:
        f = Findings(turn.text)
        for key, pattern in (
            ("text_image", _IMAGE),
            ("text_link", _LINK),
            ("html_ui", _HTML_UI),
            ("bracket_buttons", _BRACKETS),
            ("citation_marker", _CITATION),
        ):
            f.add_matches(pattern, key, scoring.RICH_TEXT_PENALTIES[key])
        result = f.finish(FIXES)

        # Elements have no offsets in the text, so they appear as flags, not spans.
        lowered = turn.text.lower()
        flags = list(result.flags)
        charged_elements = 0
        for i, el in enumerate(turn.elements):
            etype = el.get("type", "")
            if etype not in ELEMENT_TYPES:
                continue
            label = _label(el)
            if label and label.lower() in lowered:
                continue  # the answer already says it
            flags.append(f"element[{i}]:{etype}" + (f":{label}" if label else ""))
            charged_elements += 1
        element_penalty = min(charged_elements, scoring.MAX_COUNTED_PER_KEY) * (
            scoring.RICH_ELEMENT_PENALTY
        )
        fix = result.suggested_fix
        if charged_elements:
            lines = [FIXES["element"], *([fix] if fix else [])]
            fix = "\n".join(dict.fromkeys(lines))
        return MetricResult(
            score=round(max(0.0, result.score - element_penalty), 4),
            flags=tuple(flags),
            evidence=result.evidence,
            suggested_fix=fix,
        )
