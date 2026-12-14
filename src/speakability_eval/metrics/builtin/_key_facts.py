"""Key facts in an assistant turn, found by rules: the direct answer, actions, conditions,
caveats, negations and follow-up questions, each with a type, an importance and a span.

Extraction sits behind `FactExtractor`, so a different extractor (or an LLM confirmer that
checks and corrects the rule output, see `FactConfirmer`) can be added without touching
the interruption simulation. The rules are English-only heuristics. When the question
asks for a yes/no, a number, a date or a name and no such answer is found, the extraction
says `not_identified`; it never guesses.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from .spoken_duration import mask_markup, sentences

FACT_TYPES = ("direct_answer", "action", "condition", "caveat", "negation", "follow_up")
# multiple: more than one question, at least one asking for a yes/no, number, date or name;
# which part of the answer replies to which cannot be told, so no direct answer is located.
QUESTION_TYPES = ("yes_no", "number", "date", "name", "open", "multiple", "none")
# A condition's `restates_question` attribute: yes (every content word of it is in the user
# text, so it repeats the user's own premise), partly (most are: the rules cannot be sure it is
# the same condition), no.
RESTATES = ("yes", "partly", "no")
# direct_answer status: found; not_identified (the question asks for one, none matched);
# not_expected (open question such as "how do I ...", or no user text).
ANSWER_STATUSES = ("found", "not_identified", "not_expected")


@dataclass(frozen=True)
class KeyFact:
    id: int
    type: str
    importance: str  # high, medium or low
    start: int
    end: int
    text: str
    sentence: int  # index into Extraction.sentences
    label: str = ""  # e.g. yes_no, number, warning, reversal
    cue: tuple[int, int] | None = None  # the word(s) that carry a negation or reversal
    attrs: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        out = {
            "id": self.id,
            "type": self.type,
            "importance": self.importance,
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "label": self.label,
        }
        out.update(self.attrs)
        return out


@dataclass(frozen=True)
class NumberMention:
    """A number and the unit or qualifier words that complete it ("12 dollars a month")."""

    start: int
    end: int  # end of the number itself
    tail_end: int  # end of unit and qualifiers; equal to `end` when there are none
    in_answer: bool = False


@dataclass(frozen=True)
class Extraction:
    question_type: str
    direct_answer: str  # one of ANSWER_STATUSES
    facts: tuple[KeyFact, ...]
    sentences: tuple[tuple[int, int], ...]
    numbers: tuple[NumberMention, ...] = ()
    extractor: str = "rules"

    def answer(self) -> KeyFact | None:
        return next((f for f in self.facts if f.type == "direct_answer"), None)


class FactExtractor(ABC):
    name: str = "extractor"

    @abstractmethod
    def extract(self, text: str, user_text: str) -> Extraction: ...


class FactConfirmer(Protocol):
    """Optional second pass (for example an LLM judge) that confirms or corrects facts."""

    def confirm(self, text: str, user_text: str, extraction: Extraction) -> Extraction: ...


# --- shared text patterns -------------------------------------------------------------

_NUM_WORD = (
    r"(?:zero|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
    r"eighty|ninety|hundred|thousand|million|billion|half|dozen|a\s+(?:hundred|thousand|"
    r"million|dozen))"
)
_DIGITS = r"[$€£¥]?\d+(?:[.,:]\d+)*%?"
NUMBER = re.compile(
    rf"(?<![\w./-])(?:{_DIGITS}(?![\w/-])|{_NUM_WORD}(?:[\s-]+(?:and\s+)?{_NUM_WORD})*\b"
    r"|one(?=\s+(?:business\s+|working\s+)?(?:second|minute|hour|day|week|month|year|night"
    r"|dollar|euro|pound|percent|mile|kilomet|metre|meter)))",
    re.I,
)

_TIME_UNITS = (
    r"seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?|nights?|"
    r"business\s+days?|working\s+days?|calendar\s+days?"
)
_MONEY_UNITS = r"dollars?|euros?|pounds?|cents?|pence|bucks"
_DISTANCE_UNITS = (
    r"kilomet(?:re|er)s?|km|miles?|met(?:re|er)s?|feet|foot|inch(?:es)?|blocks?|minutes?\s+walk"
)
_OTHER_UNITS = (
    r"percent|per\s+cent|kilograms?|kg|grams?|litres?|liters?|gallons?|gigabytes?|GB|"
    r"megabytes?|MB|terabytes?|TB|items?|people|persons?|times|tickets?|seats?|pieces?"
)
UNIT_FAMILIES = {
    "time": _TIME_UNITS,
    "money": _MONEY_UNITS,
    "distance": _DISTANCE_UNITS,
    "any": f"{_TIME_UNITS}|{_MONEY_UNITS}|{_DISTANCE_UNITS}|{_OTHER_UNITS}",
}
_UNIT = re.compile(rf"\s*(?:an?\s+)?(?:{UNIT_FAMILIES['any']})\b", re.I)
_POST_QUALIFIER = re.compile(
    r"\s*(?:per\s+(?:month|year|week|day|night|hour|person|head|item|ticket)|"
    r"a\s+(?:month|year|week|day|night|person|head|piece)|an\s+hour|each|"
    r"or\s+(?:more|less|longer|fewer|so)|at\s+(?:most|least)|maximum|minimum|max|min|"
    r"on\s+average|tops|in\s+total|total|apart|away|long|old|late)\b",
    re.I,
)
_PRE_QUALIFIER = re.compile(
    r"(?:about|around|roughly|approximately|up\s+to|at\s+least|at\s+most|nearly|almost|over|"
    r"under|less\s+than|more\s+than|fewer\s+than|only|just|within|between)\s+$",
    re.I,
)
_STOP_NEXT = re.compile(
    r"\s*(?:and|or|to|the|a|an|of|in|on|at|for|with|is|are|was|be|it|you|so|then|but|if|"
    r"from|by|as|that|this|which)\b",
    re.I,
)
_NEXT_WORD = re.compile(r"\s*[^\W\d_][\w'-]*")

_MONTH = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november|"
    r"december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)"
)
_ORDINAL = (
    r"(?:\d{1,2}(?:st|nd|rd|th)?|(?:twenty|thirty)?-?(?:first|second|third|fourth|fifth|"
    r"sixth|seventh|eighth|ninth)|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|"
    r"sixteenth|seventeenth|eighteenth|nineteenth|twentieth|thirtieth)"
)
_WEEKDAY = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)s?"
_DATE = re.compile(
    r"(?<![\w-])(?:"
    rf"{_MONTH}\.?(?:\s+(?:the\s+)?{_ORDINAL})?(?:,?\s+(?:19|20)\d\d)?\b(?!\s*(?:be|I)\b)"
    rf"|(?:the\s+)?{_ORDINAL}\s+(?:of\s+)?{_MONTH}\b"
    rf"|{_WEEKDAY}\b"
    r"|today|tonight|tomorrow|yesterday"
    # dates named by an event: "the next billing date", "your following bill", "the same day",
    # "the start of the next billing cycle"
    r"|(?:(?:the|your|their|its)\s+)?(?:next|following|same|previous|upcoming|first|last)\s+"
    r"(?:(?:billing|business|working|calendar|payment|renewal)\s+)?"
    r"(?:date|day|cycle|period|bill|invoice|statement|month|week|year)\b"
    r"|(?:the\s+)?(?:start|end|beginning)\s+of\s+(?:(?:the|your|each|every)\s+)?"
    r"(?:(?:next|following|current|billing)\s+)*(?:month|week|year|cycle|period|day)\b"
    r"|(?:this|next|last)\s+(?:morning|afternoon|evening|week|weekend|month|year|"
    rf"{_WEEKDAY})\b"
    rf"|(?:in|within)\s+(?:{_NUM_WORD}|\d+|a|an|one)\s+(?:{_TIME_UNITS})\b"
    r"|\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}"
    r"|\d{1,2}(?::\d{2})?\s?(?:am|pm|a\.m\.|p\.m\.)(?!\w)|\d{1,2}:\d{2}(?!\d)"
    r"|noon|midnight|(?:half|quarter)\s+(?:past|to)\s+\w+|\w+\s+o'clock"
    r"|in\s+the\s+(?:morning|afternoon|evening)|in\s+(?:19|20)\d\d\b"
    r")",
    re.I,
)
_DATE_GAP = re.compile(r"^[\s,]*(?:at|on|the|of|from|by|around|about)?[\s,]*$", re.I)

_YES_NO = re.compile(
    r"(?:well,?\s+|oh,?\s+)?(yes|yeah|yep|yup|no|nope|sure|certainly|absolutely|definitely|"
    r"of\s+course|correct|not\s+really|not\s+quite|unfortunately\s+not|i'm\s+afraid\s+not|"
    r"afraid\s+not)(?=\s*[,.!;:–—-]|\s*$|\s+(?:you|it|we|they|i|that|this|there)\b)",
    re.I,
)
_NEGATIVE_ANSWER = re.compile(r"^(?:no|nope|not|unfortunately|i'm\s+afraid|afraid)\b", re.I)
_AUX = (
    r"can|could|will|would|should|do|does|did|is|are|was|were|have|has|may|might|must|"
    r"need\s+to|needs\s+to"
)
_AP = "['\u2019]"
_NEG_AUX = (
    rf"cannot|(?:can|won|isn|aren|don|doesn|didn|wasn|weren|haven|hasn|shouldn|wouldn|couldn|"
    rf"mustn){_AP}t"
)
_MIRROR = re.compile(
    rf"(?:you|it|we|they|that|this|there|he|she|i|(?:the|your|my|our)\s+[^\W\d_]+)\s+(?:(?:{_NEG_AUX})|(?:{_AUX})"
    r"(?:\s+not|\s+never)?)\b"
    rf"|(?:it|that|there|he|she){_AP}s(?:\s+not)?\b|(?:you|we|they){_AP}re(?:\s+not)?\b",
    re.I,
)
_NAME_WORD = r"[A-Z][a-z]+(?:['\u2019-][A-Za-z]+)*"
_NAME = re.compile(rf"\b{_NAME_WORD}(?:\s+(?:{_NAME_WORD}|of|de|van|von|the))*\b")
# a one-word label opening a sentence or line, just before a position: "Note: ", "Tip: "
_LABEL_BEFORE = re.compile(r"(?:^|[.!?]\s+|\n\s*)[A-Z][A-Za-z]*\s*:\s*$")
_NAME_STOP = {"I", "I'm", "I'll", "I've", "I'd", "OK", "Okay", "Yes", "No", "Sure"}

_CLAUSE_PUNCT = re.compile(r"[,;:](?=\s)|\s[–—-]\s|\s[–—]|[–—]\s")
_CLAUSE_CONJ = re.compile(
    r"\s(?=(?:but|unless|if|except|although|though|because|otherwise|however|whereas|"
    r"only\s+if|as\s+long\s+as|provided|so\s+that|before|and\s+then)\b)",
    re.I,
)

# "but only if", "even if", "and if": the linking word belongs with what follows
_NO_SPLIT_AFTER = {"only", "even", "but", "and", "or", "so", "just", "as"}

_WARNING = re.compile(
    rf"\b(?:don{_AP}t|do\s+not|never|avoid|make\s+sure|be\s+sure\s+to|be\s+careful|careful|"
    r"warning|caution|important(?=[:,])|beware|before\s+(?:you|doing|starting|trying|that|"
    r"this|resetting|unplugging))\b",
    re.I,
)
_CONDITION = re.compile(
    r"\b(?:only\s+if|if|unless|as\s+long\s+as|provided(?:\s+that)?|only\s+when|only\s+after|"
    r"except(?:\s+for)?|excluding|in\s+case|assuming|subject\s+to|"
    rf"within\s+(?:{_NUM_WORD}|\d+|a|an|one)\s+(?:{_TIME_UNITS}))\b",
    re.I,
)
# "if" that is not a condition: indirect questions and courtesy phrases.
_NOT_CONDITION = re.compile(
    r"\b(?:check|see|ask|know|wonder|tell\s+me|find\s+out|whether)\s+if\b"
    r"|\bif\s+(?:you\s+(?:like|want|wish|prefer|need\s+anything|have\s+(?:any\s+)?"
    r"(?:other\s+|more\s+|further\s+)?questions)|you'd\s+like|that\s+helps|needed|possible)\b",
    re.I,
)
_REVERSAL = re.compile(
    r"(?:but|however|although|though|that\s+said|actually|unfortunately|except\s+that|"
    r"on\s+the\s+other\s+hand|yet)\b",
    re.I,
)
_NEGATION = re.compile(
    rf"\b(?:not(?!\s+only)|never|no\s+longer|{_NEG_AUX}|neither|nor|none|nothing|"
    r"no(?!\s+(?:problem|worries|rush|trouble|need\s+to\s+worry))(?=\s+\w))\b",
    re.I,
)
_NOT_ONLY = re.compile(r"\bnot\s+(?:only|just)\b", re.I)
_CLAUSE_LEAD = re.compile(
    r"(?:\s|[,;:–—-])*(?:(?:and|or|so|then|next|first|now|please|finally|also|"
    r"just|after\s+that|once\s+done|second|third|lastly)\b[\s,]*)*",
    re.I,
)
_IMPERATIVE = re.compile(
    r"(?:unplug|plug|wait|press|hold|click|tap|select|choose|go|open|close|turn|switch|"
    r"restart|reboot|reset|enter|type|call|contact|email|text|send|bring|take|check|use|try|"
    r"visit|sign|log|install|update|remove|add|pay|book|keep|put|set|connect|disconnect|"
    r"charge|back|save|delete|cancel|confirm|fill|submit|upload|download|ask|tell|give|return|"
    r"drive|head|follow|scroll|find|look|pick|write|drink|eat|apply|run|stop|start|leave|"
    r"place|insert|release|clear|power|unscrew|replace|order|print|reply|wear|store|pack|"
    r"lift|wipe|clean|rinse|dry|unlock|lock|fold|attach|detach|tighten|loosen|push|pull|"
    r"slide|shut|empty|label|ship|show|note|share|review|tighten|disable|enable|"
    r"refresh|reinstall|uninstall)\b"
    r"|you(?:'ll|\s+will)?\s+(?:should|need\s+to|have\s+to|must|will\s+need\s+to|"
    r"need\s+to)\s+\w+",
    re.I,
)
_LET_ME = re.compile(r"let\s+(?:me|us)\b|let's\b", re.I)
_PROCEDURAL = re.compile(
    r"\bhow\s+(?:do|can|should|would)\s+(?:i|we)\b|\bhow\s+to\b|what\s+should\s+i", re.I
)

_FILLER = re.compile(
    r"^(?:(?:thanks|thank\s+you|ok|okay|hi|hello|hey|so|and|also|but|please|great|cool|"
    r"right|well)\b[\s,!.]*)+",
    re.I,
)
_YES_NO_Q = re.compile(
    rf"^(?:{_AUX}|am|shall|{_NEG_AUX}|is\s+there|are\s+there)\b",
    re.I,
)
_Q_PATTERNS = [
    (
        "date",
        re.compile(
            r"\b(?:when|what\s+time|what\s+date|what\s+day|which\s+day|by\s+when|"
            r"how\s+soon|until\s+when)\b",
            re.I,
        ),
    ),
    (
        "number",
        re.compile(
            r"\bhow\s+(?:many|much|long|far|old|big|often|fast|tall|heavy)\b|"
            r"\bwhat(?:'s|\s+is|\s+are|\s+does|\s+do)\s+(?:the\s+|it\s+|that\s+)?"
            r"(?:price|cost|fee|charge|rate|total)",
            re.I,
        ),
    ),
    (
        "name",
        re.compile(
            r"\b(?:who|whom|whose|which|where)\b|\bwhat(?:'s|\s+is)\s+"
            r"(?:the\s+|your\s+|his\s+|her\s+|their\s+)?name\b",
            re.I,
        ),
    ),
    ("open", re.compile(r"\b(?:how|why|what)\b", re.I)),
]


def question_sentence(user_text: str) -> str:
    """The last question in the user text, or its last sentence."""
    parts = [user_text[s:e].strip() for s, e in sentences(user_text)]
    questions = [p for p in parts if p.endswith("?")]
    return (questions or parts or [""])[-1]


# A second question joined to the first: "How much is it, and how fast is it?"
_AND_QUESTION = re.compile(
    r",?\s+and\s+(?=(?:what|when|where|who|which|why|how)\b|"
    r"(?:is|are|can|could|do|does|did|will|would|should|has|have)\s+"
    r"(?:i|it|there|that|this|they|we|you|he|she|the|my|your|our)\b)",
    re.I,
)
# A courtesy question is not one the answer has to locate: "Can you help me?"
_COURTESY_Q = re.compile(
    r"^(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?help(?:\s+me)?(?:\s+please)?|"
    r"(?:are\s+you\s+there|anyone\s+there))\W*$",
    re.I,
)


def question_parts(user_text: str) -> list[str]:
    """Every question the user asks: each sentence ending in "?", split again where a second
    question is joined with "and"; courtesy questions are left out. Without a question mark,
    the last sentence."""
    parts = [user_text[s:e].strip() for s, e in sentences(user_text)]
    questions = [p for p in parts if p.endswith("?")]
    if not questions:
        return parts[-1:]
    out = []
    for q in questions:
        for piece in _AND_QUESTION.split(q):
            piece = piece.strip()
            if piece and not _COURTESY_Q.match(_FILLER.sub("", piece).lstrip()):
                out.append(piece)
    return out or questions[-1:]


def classify_question(user_text: str) -> tuple[str, str]:
    """(question type, unit family for number questions). Several questions of which at least
    one expects a yes/no, number, date or name give `multiple`; several open ones `open`."""
    parts = question_parts(user_text)
    if len(parts) > 1:
        kinds = {_classify_one(p)[0] for p in parts}
        return ("multiple", "") if kinds - {"open", "none"} else ("open", "")
    return _classify_one(parts[0] if parts else "")


def _classify_one(q: str) -> tuple[str, str]:
    if not q:
        return "none", ""
    stripped = _FILLER.sub("", q).lstrip()
    best: tuple[int, str] | None = None
    for qtype, pattern in _Q_PATTERNS:
        m = pattern.search(stripped)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), qtype)
    if _YES_NO_Q.match(stripped) and (best is None or best[0] > 0):
        return "yes_no", ""
    if best is None:
        return ("yes_no", "") if _YES_NO_Q.search(stripped) else ("open", "")
    qtype = best[1]
    family = ""
    if qtype == "number":
        low = stripped.lower()
        if re.search(r"how\s+(?:long|often|old)", low):
            family = "time"
        elif re.search(r"how\s+far", low):
            family = "distance"
        elif re.search(r"cost|price|fee|charge|pay|how\s+much\s+(?:is|are|will|does|do)\b", low):
            family = "money"
        else:
            family = "any"
    return qtype, family


# --- a condition that repeats the user's own premise --------------------------------------

# Cues a restated premise can carry. "only if" narrows the premise to the only case, so it is
# at most "partly"; "unless", "except", "within N days" and the rest reverse or add a limit of
# their own and are never a restatement.
_RESTATING_CUES = {"if", "as long as", "provided", "provided that", "assuming"}
_NARROWING_CUES = {"only if", "only when", "only after"}
_FUNCTION_WORDS = set(
    """a an the and or but so then than that this these those there here it its i me my mine we
    us our you your yours he she his her him they them their is are was were be been being am do
    does did done doing have has had having can could will would shall should may might must
    to of in on at for with from by as into onto up out off over under about after before also
    just very too still even again some any each every all both what which who whom whose when
    where why how get gets got want wants""".split()
)
_NEGATION_WORDS = {"not", "never", "no", "none", "nothing", "neither", "nor", "without", "cannot"}
_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower().replace("’", "'"))


def _has_negation(words: Sequence[str]) -> bool:
    return any(w in _NEGATION_WORDS or w.endswith("n't") for w in words)


def restates_question(condition: str, user_text: str) -> str:
    """Whether a condition repeats what the user already said (`RESTATES`).

    "yes": led by a plain cue (if, as long as, provided, assuming), with at least one content
    word, every content word (stemmed; pronouns and function words left out, numbers kept) in
    the user text. "partly": at least half of its content words are there, or all are but the
    cue narrows ("only if"). "no" otherwise, always for a cue that reverses or adds a limit
    (unless, except, within N days), and when one side has a negation and the other not."""
    cue = _CONDITION.match(condition)
    if not cue or not user_text.strip():
        return "no"
    cue_text = " ".join(cue.group().lower().split())
    if cue_text not in _RESTATING_CUES | _NARROWING_CUES:
        return "no"
    words = _words(condition[cue.end() :])
    content = {_stem(w) for w in words if w not in _FUNCTION_WORDS and w not in _NEGATION_WORDS}
    content.discard("")
    if not content:
        return "no"
    user_words = _words(user_text)
    if _has_negation(words) != _has_negation(user_words):
        return "no"  # "if you don't pay by card" against "if I pay by card": the opposite case
    shared = content & {_stem(w) for w in user_words}
    if len(shared) * 2 < len(content):
        return "no"
    return "yes" if shared == content and cue_text in _RESTATING_CUES else "partly"


def is_reversal_cue(text: str, pos: int) -> bool:
    """Whether the cue of a negation fact at `pos` is a reversal word (but, however, ...)."""
    return bool(_REVERSAL.match(text, pos))


def clause_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Clauses of text[start:end], split at , ; : dashes and before linking words."""
    cuts = {start, end}
    for m in _CLAUSE_PUNCT.finditer(text, start, end):
        cuts.add(m.end() if text[m.start()] in ",;:" else m.start())
    for m in _CLAUSE_CONJ.finditer(text, start, end):
        before = text[start : m.start()].rstrip()
        last = before.rsplit(None, 1)[-1].lower() if before else ""
        if before and before[-1].isalnum() and last not in _NO_SPLIT_AFTER:
            cuts.add(m.start())
    bounds = sorted(cuts)
    out = []
    for a, b in zip(bounds, bounds[1:], strict=False):
        a, b = trim(text, a, b)
        if b > a:
            out.append((a, b))
    return out


def trim(text: str, start: int, end: int) -> tuple[int, int]:
    """Drop surrounding space and trailing sentence punctuation from a span."""
    while start < end and (text[start].isspace() or text[start] in ",;:–—-"):
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] in ".,;:!?–—-"):
        end -= 1
    return start, end


def _content_start(text: str, start: int, end: int) -> int:
    m = _CLAUSE_LEAD.match(text, start, end)
    return m.end() if m else start


def number_mentions(text: str, family: str = "any") -> list[NumberMention]:
    """Numbers outside markup (list markers are not numbers), with their unit and qualifiers."""
    unit = re.compile(rf"\s*(?:an?\s+)?(?:{UNIT_FAMILIES[family]})\b", re.I)
    text = mask_markup(text)
    out: list[NumberMention] = []
    for m in NUMBER.finditer(text):
        tail = m.end()
        u = unit.match(text, tail) if family != "any" else _UNIT.match(text, tail)
        if u:
            tail = u.end()
        while q := _POST_QUALIFIER.match(text, tail):
            tail = q.end()
        out.append(NumberMention(m.start(), m.end(), tail))
    return out


class RuleFactExtractor(FactExtractor):
    """Deterministic English rules. See the module docstring for what they cover."""

    name = "rules"

    def extract(self, text: str, user_text: str) -> Extraction:
        qtype, family = classify_question(user_text)
        sents = tuple((s, e) for s, e in (trim(text, a, b) for a, b in sentences(text)) if e > s)
        facts: list[dict[str, Any]] = []
        numbers = number_mentions(text)

        answer = self._direct_answer(text, sents, qtype, family)
        status = "not_expected" if qtype in ("open", "none") else "not_identified"
        if answer is not None:
            status = "found"
            facts.append(answer)
            numbers = [
                NumberMention(
                    n.start, n.end, n.tail_end, answer["start"] <= n.start < answer["end"]
                )
                for n in numbers
            ]

        procedural = bool(_PROCEDURAL.search(question_sentence(user_text)))
        for si, (s, e) in enumerate(sents):
            sentence = text[s:e]
            if sentence.endswith("?") or text[e : e + 1] == "?":
                facts.append(self._fact("follow_up", "low", s, e, si, text))
                continue
            if _LET_ME.match(text, _content_start(text, s, e)) and re.search(r"\bknow\b", sentence):
                facts.append(self._fact("follow_up", "low", s, e, si, text))
                continue
            warned_until = -1
            for cs, ce in clause_spans(text, s, e):
                if cs < warned_until and _WARNING.search(text, cs, ce):
                    continue  # already part of the warning that began earlier in this sentence
                new = self._clause_facts(text, cs, ce, si, s, e, procedural, answer)
                if any(f["type"] == "caveat" for f in new):
                    warned_until = max(f["end"] for f in new if f["type"] == "caveat")
                facts.extend(new)

        has_anchor = {f["sentence"] for f in facts if f["type"] in ("direct_answer", "action")}
        built: list[KeyFact] = []
        for i, f in enumerate(
            sorted(facts, key=lambda f: (f["start"], f["type"] != "direct_answer"))
        ):
            if (
                f["type"] == "condition"
                and f["importance"] == "medium"
                and f["sentence"] in has_anchor
            ):
                f["importance"] = "high"
            if f["type"] == "condition":
                f["attrs"] = {
                    **f["attrs"],
                    "restates_question": restates_question(f["text"], user_text),
                }
            built.append(KeyFact(id=i, **f))
        return Extraction(qtype, status, tuple(built), sents, tuple(numbers), self.name)

    # -- helpers --------------------------------------------------------------------

    @staticmethod
    def _fact(
        ftype: str,
        importance: str,
        start: int,
        end: int,
        sentence: int,
        text: str,
        label: str = "",
        cue: tuple[int, int] | None = None,
        attrs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        start, end = trim(text, start, end)
        return {
            "type": ftype,
            "importance": importance,
            "start": start,
            "end": end,
            "text": text[start:end],
            "sentence": sentence,
            "label": label or ftype,
            "cue": cue,
            "attrs": attrs or {},
        }

    def _clause_facts(self, text, cs, ce, si, sent_start, sent_end, procedural, answer):
        lead = _content_start(text, cs, ce)
        out = []
        in_answer = answer is not None and answer["start"] < ce and cs < answer["end"]
        if _WARNING.search(text, cs, ce):
            # "Warning: this erases your settings": the label is not the warning, the whole
            # statement is, so it runs from the cue clause to the end of the sentence.
            out.append(self._fact("caveat", "high", cs, sent_end, si, text, "warning"))
            return out
        cond = _CONDITION.search(text, cs, ce)
        # look a little before the clause too: "check | if the light is green"
        if cond and not _NOT_CONDITION.search(text[max(sent_start, cs - 25) : ce]):
            out.append(self._fact("condition", "medium", cond.start(), ce, si, text))
            if cond.start() > lead:  # "Call us if it fails": the action comes first
                ce_action = cond.start()
                if _IMPERATIVE.match(text, lead, ce_action) and not _LET_ME.match(text, lead):
                    out.append(self._action(text, lead, ce_action, si, procedural))
            return out
        rev = _REVERSAL.match(text, lead, ce)
        if rev and _NOT_ONLY.search(text, sent_start, cs) and rev.group().lower() == "but":
            rev = None  # "not only cheaper but faster" adds, it does not reverse
        if rev:
            # "but not for ...": a reversal carried by a negation is as strong as one
            negated = _NEGATION.match(text, rev.end() + 1, ce)
            # "However, it excludes renewals": a clause that is only the cue word (the comma
            # split it off) stands for the statement it introduces, to the end of the sentence.
            end = sent_end if trim(text, rev.end(), ce)[1] <= rev.end() else ce
            out.append(
                self._fact(
                    "negation",
                    "high" if negated else "medium",
                    cs,
                    end,
                    si,
                    text,
                    "negation" if negated else "reversal",
                    cue=rev.span(),
                    attrs={"clause_initial": True, "sentence_initial": cs == sent_start},
                )
            )
            return out
        neg = _NEGATION.search(text, cs, ce)
        if neg and not (in_answer and answer["label"] == "yes_no" and neg.start() < answer["end"]):
            initial = neg.start() <= lead
            out.append(
                self._fact(
                    "negation",
                    "high",
                    cs,
                    ce,
                    si,
                    text,
                    "negation",
                    cue=neg.span(),
                    attrs={
                        "clause_initial": initial,
                        "sentence_initial": initial and cs == sent_start,
                    },
                )
            )
        if _IMPERATIVE.match(text, lead, ce) and not _LET_ME.match(text, lead):
            out.append(self._action(text, lead, ce, si, procedural))
        return out

    def _action(self, text, start, end, si, procedural):
        return self._fact("action", "high" if procedural else "medium", start, end, si, text)

    def _direct_answer(self, text, sents, qtype, family):
        if qtype == "yes_no":
            return self._yes_no(text, sents)
        if qtype == "number":
            return self._number(text, sents, family)
        if qtype == "date":
            return self._date(text, sents)
        if qtype == "name":
            return self._name(text, sents)
        return None

    def _yes_no(self, text, sents):
        clauses = [
            (si, cs, ce) for si, (s, e) in enumerate(sents) for cs, ce in clause_spans(text, s, e)
        ]
        for si, cs, ce in clauses:  # an explicit yes or no opening any clause
            m = _YES_NO.match(text, _content_start(text, cs, ce), ce)
            if m:
                neg = bool(_NEGATIVE_ANSWER.match(m.group(1)))
                return self._fact(
                    "direct_answer",
                    "high",
                    m.start(1),
                    m.end(1),
                    si,
                    text,
                    "yes_no",
                    attrs={"polarity": "negative" if neg else "positive"},
                )
        for si, cs, ce in clauses:  # otherwise the question mirrored: "you can", "it isn't"
            m = _MIRROR.match(text, _content_start(text, cs, ce), ce)
            if m:
                neg = bool(re.search(rf"\b(?:not|never|{_NEG_AUX})\b", m.group(), re.I))
                return self._fact(
                    "direct_answer",
                    "high",
                    m.start(),
                    m.end(),
                    si,
                    text,
                    "yes_no",
                    attrs={"polarity": "negative" if neg else "positive"},
                )
        return None

    def _number(self, text, sents, family):
        free = (
            re.search(r"\b(?:free|no\s+charge|nothing)\b", text, re.I)
            if family == "money"
            else None
        )
        for n in number_mentions(text, family if family != "any" else "any"):
            has_unit = n.tail_end > n.end or text[n.start] in "$€£¥"
            has_unit = has_unit or text[n.start : n.end].endswith("%")
            if family != "any" and not has_unit:
                continue
            if free and free.start() < n.start:
                break
            start = n.start
            pre = _PRE_QUALIFIER.search(text, max(0, n.start - 20), n.start)
            if pre:
                start = pre.start()
            return self._fact(
                "direct_answer",
                "high",
                start,
                n.tail_end,
                self._sentence_of(sents, start),
                text,
                "number",
            )
        if free:
            return self._fact(
                "direct_answer",
                "high",
                free.start(),
                free.end(),
                self._sentence_of(sents, free.start()),
                text,
                "number",
            )
        return None

    def _date(self, text, sents):
        matches = list(_DATE.finditer(text))
        if not matches:
            return None
        start, end = matches[0].span()
        for m in matches[1:]:
            if _DATE_GAP.match(text[end : m.start()]):
                end = m.end()
            else:
                break
        return self._fact(
            "direct_answer", "high", start, end, self._sentence_of(sents, start), text, "date"
        )

    def _name(self, text, sents):
        starts = {s for s, _ in sents}
        for m in _NAME.finditer(text):
            tokens = list(re.finditer(r"\S+", m.group()))
            while tokens and tokens[-1].group() in ("of", "de", "van", "von", "the"):
                tokens.pop()
            words = [t.group() for t in tokens]
            if not words or (len(words) == 1 and words[0] in _NAME_STOP):
                continue
            opens = m.start() in starts or bool(_LABEL_BEFORE.search(text, 0, m.start()))
            if opens and len(words) < 2:
                # a single capitalised word opening a sentence, or following a label such as
                # "Note:", is not a name
                continue
            end = m.start() + tokens[-1].end()
            si = self._sentence_of(sents, m.start())
            return self._fact("direct_answer", "high", m.start(), end, si, text, "name")
        return None

    @staticmethod
    def _sentence_of(sents, pos):
        index = 0
        for i, (s, _) in enumerate(sents):
            if s <= pos:
                index = i
        return index
