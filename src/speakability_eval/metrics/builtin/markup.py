"""markup: markdown, HTML, JSON, code fences, emoji and symbols that read badly aloud."""

from __future__ import annotations

import re

from ...scoring import MARKUP_PENALTIES as P
from ..base import Context, MetricResult, Turn
from ._common import Findings, RuleMetric

MARKDOWN_LINE = (
    "Never use markdown such as headings, bold, italics, backticks, links or rules; "
    "write plain spoken sentences."
)
FIXES = {
    "code_fence": "Never read out code or code blocks; describe what the code does in a sentence.",
    "json": "Never output JSON or other structured data; say the key facts in plain sentences.",
    "html": "Never use HTML tags or entities.",
    "html_entity": "Never use HTML tags or entities.",
    "heading": MARKDOWN_LINE,
    "md_link": MARKDOWN_LINE,
    "emphasis": MARKDOWN_LINE,
    "inline_code": MARKDOWN_LINE,
    "blockquote": MARKDOWN_LINE,
    "hr": MARKDOWN_LINE,
    "emoji": "Never use emoji.",
    "symbol": (
        "Write symbols and arrows as words, for example 'to' for an arrow and "
        "'greater than or equal to' for >=."
    ),
}

_FENCE = re.compile(r"```.*?(?:```|\Z)", re.S)
_JSON_START = re.compile(r'\{\s*"[^"\n]*"\s*:|\[\s*\{\s*"')
_TAGS = (
    "a|abbr|article|audio|b|blockquote|body|br|button|center|code|div|em|font|form|h[1-6]|"
    "head|hr|html|i|iframe|img|input|li|ol|p|pre|script|section|select|span|strong|style|"
    "sub|sup|svg|table|td|th|title|tr|u|ul|video"
)
_HTML = re.compile(rf"</?(?:{_TAGS})(?:\s+[^<>]*?)?\s*/?>", re.I)
_ENTITY = re.compile(r"&(?:amp|lt|gt|quot|apos|nbsp|#\d+|#x[0-9a-fA-F]+);")
_MD_LINK = re.compile(r"!?\[[^\]\n]+\]\([^)\s]+(?:\s+\"[^\"]*\")?\)")
_HEADING = re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+\S[^\n]*")
_BOLD = re.compile(
    r"(?<![\w*])\*\*(?=\S)[^\n]+?(?<=\S)\*\*(?![\w*])|(?<![\w_])__(?=\S)[^\n]+?(?<=\S)__(?![\w_])"
)
_STRIKE = re.compile(r"~~[^~\n]+~~")
_ITALIC = re.compile(
    r"(?<![\w*])\*(?=[^\s*])[^*\n]*?(?<=[^\s*])\*(?![\w*])"
    r"|(?<![\w_])_(?=[^\s_])[^_\n]*?(?<=[^\s_])_(?![\w_])"
)
_INLINE_CODE = re.compile(r"`[^`\n]+`")
_BLOCKQUOTE = re.compile(r"(?m)^[ \t]*>[ \t]+\S[^\n]*")
_HR = re.compile(r"(?m)^[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*$")
_E_RANGES = [
    "\U0001f300-\U0001faff",  # pictographs, emoticons, transport, supplemental symbols
    "\u2600-\u27bf",  # misc symbols and dingbats
    "\u2b05-\u2b07\u2b1b\u2b1c\u2b50\u2b55",
    "\u231a\u231b\u23e9-\u23f3\u23f8-\u23fa",
    "\u2705\u2728\u274c\u2764",
]
_E = "[" + "".join(_E_RANGES) + "]"
_ONE = _E + "[\U0001f3fb-\U0001f3ff]?\ufe0f?"  # base, optional skin tone, optional emoji form
_EMOJI = re.compile(
    "[\U0001f1e6-\U0001f1ff]{2}"  # flags
    "|[0-9#*]\ufe0f?\u20e3"  # keycaps
    f"|{_ONE}(?:\u200d{_ONE})*"  # single emoji or zero-width-joiner sequence
)
_SYMBOL = re.compile(
    "[\u2190-\u21ff\u27f0-\u27ff\u2900-\u297f\u2b00-\u2bff]"  # arrows
    "|[\u2022\u25cf\u25cb\u25e6\u25aa\u25ab\u25a0\u25a1\u25b2\u25b3\u25b6\u25ba\u25bc\u25bd"
    "\u25c6\u25c7\u2023\u2219]"  # bullets and shapes
    "|[\u2500-\u259f]"  # box drawing
    "|[\u2265\u2264\u2260\u2248\u00b1\u221e\u221a\u2211\u2206\u222b\u2261]"  # math
    r"|<-+>|-+>|<-+|=+>|<=|>=|!=|==|~(?=\d)|(?<![\w&])#[A-Za-z]\w+"
)


def _json_end(text: str, start: int) -> int:
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                return i + 1
    return len(text)


class MarkupMetric(RuleMetric):
    id = "markup"
    description = (
        "Markdown, HTML, JSON, code fences, emoji and symbols that a voice would read badly."
    )

    def score(self, turn: Turn, context: Context) -> MetricResult:
        text = turn.text
        f = Findings(text)
        f.add_matches(_FENCE, "code_fence", P["code_fence"])
        pos = 0
        while m := _JSON_START.search(text, pos):
            end = _json_end(text, m.start())
            f.add(m.start(), end, "json", P["json"])
            pos = max(end, m.end())
        f.add_matches(_HTML, "html", P["html"])
        f.add_matches(_ENTITY, "html_entity", P["html_entity"])
        f.add_matches(_MD_LINK, "md_link", P["md_link"])
        f.add_matches(_HEADING, "heading", P["heading"])
        f.add_matches(_BOLD, "emphasis", P["emphasis"])
        f.add_matches(_STRIKE, "emphasis", P["emphasis"])
        f.add_matches(_ITALIC, "emphasis", P["emphasis"])
        f.add_matches(_INLINE_CODE, "inline_code", P["inline_code"])
        f.add_matches(_BLOCKQUOTE, "blockquote", P["blockquote"])
        f.add_matches(_HR, "hr", P["hr"])
        f.add_matches(_EMOJI, "emoji", P["emoji"])
        f.add_matches(_SYMBOL, "symbol", P["symbol"])
        return f.finish(FIXES)
