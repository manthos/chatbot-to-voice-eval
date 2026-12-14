"""Correctness guard, deterministic part: did the rewrite keep the facts?

`compare_text(before, after)` reads two versions of one answer and reports the numbers,
quantities, clock times, dates, codes, negations and conditions that disappeared, appeared or
changed. A fact written differently is not a change: "14:30" and "two thirty p.m.", "5 km" and
"five kilometers", "05/01/2026" and "January fifth, twenty twenty-six" agree
(see `spoken_forms.py`).

Every finding is either

- `suspected`: the rules are fairly sure a fact was lost, added or altered, or
- `undetermined`: the rules cannot tell (a unit dropped, a conversion rounded, a condition or
  negation that may have been reworded).

A turn with a suspected finding is never counted as fixed by `compare`; undetermined ones are
reported and nothing more. This is a regex heuristic for English: it does not read meaning,
so a fact can be lost in words it does not look at (names, instructions, yes or no).
Whatever it does not recognise is not compared.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from . import spoken_forms as sf
from .metrics.builtin.spoken_duration import strip_markup

SUSPECTED = "suspected"
UNDETERMINED = "undetermined"
OK = "ok"
IDENTICAL = "identical"

KINDS = ("number", "time", "date", "code", "negation", "condition")
NOTICE = (
    "Rule-based check for numbers, dates, times, codes, negations and conditions that "
    "disappeared, appeared or changed. A heuristic for English: it cannot read meaning, so "
    "other lost facts go unnoticed, and a reworded fact it cannot match shows up as a finding."
)


@dataclass(frozen=True)
class Finding:
    kind: str  # one of KINDS
    change: str  # disappeared, appeared, changed
    status: str  # suspected, undetermined
    before: str | None
    after: str | None
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "change": self.change,
            "status": self.status,
            "before": self.before,
            "after": self.after,
            "note": self.note,
        }

    def describe(self) -> str:
        what = {
            "disappeared": f"{self.before!r} is missing",
            "appeared": f"{self.after!r} is new",
            "changed": f"{self.before!r} became {self.after!r}",
        }[self.change]
        return f"{self.kind}: {what}" + (f" ({self.note})" if self.note else "")


@dataclass(frozen=True)
class GuardResult:
    status: str  # identical, ok, undetermined, suspected
    findings: tuple[Finding, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {"status": self.status, "findings": [f.as_dict() for f in self.findings]}


# --- reading a text ------------------------------------------------------------------------

_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_MARKER = re.compile(r"\[\d{1,3}\]|\(\d{1,2}\)")
_PHONE = re.compile(
    r"(?<![\w.])(?:\+?\d{1,3}[\s.-])?(?:\(\d{2,4}\)\s?|\d{2,4}[\s.-])?\d{3,4}[\s.-]\d{3,4}(?![\w])"
)
_DIGIT_WORDS = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}
_DIGIT_ALT = "|".join(_DIGIT_WORDS)
_SPOKEN_DIGITS = re.compile(
    rf"\b(?:(?:(?:{_DIGIT_ALT})\s+hundred|(?:{_DIGIT_ALT}))\b[\s,-]*){{4,}}", re.I
)
MIN_CODE_DIGITS = 7
_YEAR_RANGE = re.compile(r"(?:19|20)\d\d\s*[-–]\s*(?:19|20)\d\d")

_CONTRACTION = re.compile(r"'(?:s|re|ve|ll|d|m)$")
_SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")
_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)*|\d+(?:\.\d+)?|[,:]")

_STOP = set(
    """a an the and or but so then than that this these those there here it its it's i me my we
    our you your he she his her him they them their is are was were be been being am do does did
    done doing have has had having can could will would shall should may might must to of in on
    at for with from by as into onto up out off over under about after before also just very
    too only still even again more most some any each every all both what which who whom whose
    when where why how if unless otherwise not no never none nothing nobody nowhere neither nor
    without cannot let lets get got""".split()
)

_NEGATIONS = {
    "not",
    "never",
    "no",
    "none",
    "nothing",
    "nobody",
    "nowhere",
    "neither",
    "nor",
    "without",
    "cannot",
}
_NO_IDIOMS = {"problem", "worries", "worry", "matter", "doubt"}
# Words that carry a negative meaning without a negation word ("avoid it", "only in the app").
_NEGATIVE_MEANING = set(
    """avoid stop only unable impossible prohibited forbidden refrain fail fails lack lacks
    instead rather except exclude excluded unavailable disable disabled remove skip leave keep
    retain""".split()
)
_CONDITION_CUES = {"if", "unless", "provided", "assuming", "except", "otherwise"}
_CONDITION_PHRASES = (("as", "long", "as"), ("in", "case"), ("depending", "on"))
# A closing offer or pleasantry ("If you have any other questions, feel free to ask", "Let me know
# if you'd like help with that") is not a condition of the answer. A condition is read as one only
# when every content word of its clause is offer vocabulary and every content word of the rest of
# its sentence is pleasantry vocabulary; "if you'd like to cancel", "if the issue persists" and
# "if you need help resetting the Hub, hold the button" stay conditions.
_OFFER_WORDS = """question concern other another more further additional extra anything else
    help assist assistance detail information info clarification clarify explain explanation
    elaborate hear know learn talk ask answer tip suggestion advice guidance like want need prefer
    wish come comes arise arises us""".split()
_PLEASANT_WORDS = """feel free ask let know happy glad help here reach contact call chat tell say
    please anytime hesitate support team ready available always welcome thank thanks hope
    anything else more need us""".split()
CONTEXT_WORDS = 3  # content words after a negation that identify what it is about
CONDITION_WORDS = 6
MIN_SHARED_RATIO = 0.34  # of the shorter context
PRESENT_RATIO = 0.5  # words of a cue found elsewhere in the other text: reworded, not gone


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s", "ly"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeiouls":
        word = word[:-1]
    return word


_OFFER_STEMS = frozenset(_stem(w) for w in _OFFER_WORDS)
_PLEASANT_STEMS = frozenset(_stem(w) for w in _PLEASANT_WORDS) | _OFFER_STEMS


def _is_content(word: str) -> bool:
    return (
        word not in _STOP
        and not word[0].isdigit()
        and not sf.is_number_word(word)
        and word not in (",", ":")
        and len(word) > 1
    )


@dataclass(frozen=True)
class Cue:
    kind: str  # negation or condition
    text: str  # the cue word and what follows, for the report
    stems: frozenset[str]
    sentence: int  # index of the sentence, for answers like "No."
    answer: bool = False  # a bare yes/no answer ("No, ...")


@dataclass
class Facts:
    quantities: list[sf.Quantity]
    times: list[sf.ClockTime]
    dates: list[sf.DateRef]
    codes: list[tuple[str, str]]  # (digits, as written)
    negations: list[Cue]
    conditions: list[Cue]
    stems: set[str]  # every content word of the text
    # (content words, negative-meaning words) of the sentences that have such a word
    negative_sentences: list[tuple[set[str], set[str]]]
    # content words left once every number, quantity (unit included), time, date and code is
    # taken out: what the text says around its values
    rest_stems: set[str] = field(default_factory=set)


def _clean(text: str) -> str:
    text = strip_markup(text).replace("’", "'")
    for pattern in (_URL, _EMAIL, _MARKER):
        text = pattern.sub(" ", text)
    return text


def _blank(text: str, start: int, end: int) -> str:
    return text[:start] + " " * (end - start) + text[end:]


def _codes(text: str) -> tuple[list[tuple[str, str]], str]:
    """Long digit groups (phone numbers, references), written or spoken digit by digit."""
    found: list[tuple[str, str]] = []
    for m in _PHONE.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if len(digits) >= MIN_CODE_DIGITS and not _YEAR_RANGE.fullmatch(m.group()):
            found.append((digits, m.group()))
            text = _blank(text, m.start(), m.end())
    for m in _SPOKEN_DIGITS.finditer(text):
        words = re.findall(r"[a-z]+", m.group().lower())
        digits = "".join("00" if w == "hundred" else _DIGIT_WORDS[w] for w in words)
        found.append((digits, m.group().strip()))
        text = _blank(text, m.start(), m.end())
    return found, text


def _sentences(text: str) -> list[list[str]]:
    out = []
    for raw in _SENTENCE.split(text.lower()):
        toks = [_CONTRACTION.sub("", t) for t in _TOKEN.findall(raw)]
        if toks:
            out.append(toks)
    return out


def _context(tokens: list[str], start: int, limit: int, stop_at_comma: bool) -> list[str]:
    """Stems of up to `limit` content words from `start`, stopping at a comma or colon when
    asked to (a condition runs to the comma, a negation to the end of its phrase)."""
    out: list[str] = []
    for tok in tokens[start:]:
        if tok in (",", ":"):
            if stop_at_comma:
                break
            continue
        if tok in _NEGATIONS or tok in _CONDITION_CUES or tok.endswith("n't"):
            continue
        if _is_content(tok):
            out.append(_stem(tok))
            if len(out) >= limit:
                break
    return out


def _closing_offer(toks: list[str], at: int, cut: int) -> bool:
    """Is the `if` clause at `at` (its words start at `cut`) a closing offer or a pleasantry?"""
    clause = _context(toks, cut, len(toks), True)
    if not clause or not all(w in _OFFER_STEMS for w in clause):
        return False
    end = cut
    while end < len(toks) and toks[end] not in (",", ":"):
        end += 1
    rest = [_stem(t) for t in toks[:at] + toks[end:] if _is_content(t) and not t.endswith("n't")]
    return all(w in _PLEASANT_STEMS for w in rest)


def _shown(toks: list[str], start: int, count: int) -> str:
    return " ".join(t for t in toks[start : start + count + 1] if t not in (",", ":"))[:80]


def _cues(sentences: list[list[str]]) -> tuple[list[Cue], list[Cue]]:
    negations: dict[tuple[int, frozenset[str]], Cue] = {}
    conditions: dict[frozenset[str], Cue] = {}
    for si, toks in enumerate(sentences):
        for i, tok in enumerate(toks):
            nxt = toks[i + 1] if i + 1 < len(toks) else ""
            prev = toks[i - 1] if i else ""
            is_neg = tok in _NEGATIONS or tok.endswith("n't")
            if is_neg and not (
                (tok == "no" and nxt in _NO_IDIOMS)
                or (tok == "not" and nxt == "only")
                or (tok == "not" and prev == "or")
            ):
                answer = tok == "no" and nxt == "," and i == 0
                stems = frozenset(_context(toks, i + 1, CONTEXT_WORDS, True))
                shown = _shown(toks, i, 3)
                negations.setdefault(
                    (-1 if answer else si, stems), Cue("negation", shown, stems, si, answer)
                )
            cond = tok in _CONDITION_CUES or any(
                tuple(toks[i : i + len(p)]) == p for p in _CONDITION_PHRASES
            )
            if cond and not (tok == "if" and prev == "as"):
                cut = i + 1
                if tok == "if" and _closing_offer(toks, i, cut):
                    continue
                stems_list = _context(toks, cut, CONDITION_WORDS, tok != "otherwise")
                if len(stems_list) < 2 and tok != "otherwise":
                    stems_list = _context(toks, cut, CONDITION_WORDS, False)
                stems = frozenset(stems_list)
                if stems:
                    shown = _shown(toks, i, 6)
                    conditions.setdefault(stems, Cue("condition", shown, stems, si))
    return list(negations.values()), list(conditions.values())


def extract(text: str) -> Facts:
    cleaned = _clean(text)
    date_refs, rest = sf.dates(cleaned)
    times, rest = sf.clock_times(rest)
    codes, rest = _codes(rest)
    quantities = sf.quantities(rest)
    residual = rest
    for q in quantities:
        residual = _blank(residual, q.start, q.end)
    rest_stems = {_stem(t) for toks in _sentences(residual) for t in toks if _is_content(t)}
    sentences = _sentences(cleaned)
    negations, conditions = _cues(sentences)
    stems: set[str] = set()
    negative: list[tuple[set[str], set[str]]] = []
    for toks in sentences:
        sent = {_stem(t) for t in toks if _is_content(t)}
        stems |= sent
        markers = {_stem(t) for t in toks if t in _NEGATIVE_MEANING}
        if markers:
            negative.append((sent, markers))
    return Facts(
        quantities, times, date_refs, codes, negations, conditions, stems, negative, rest_stems
    )


# --- comparing -----------------------------------------------------------------------------


def _same_amount(a: sf.Quantity, b: sf.Quantity) -> bool:
    if a.family != b.family:
        return False
    if a.family == "temperature" and a.unit and b.unit:
        scales = {a.unit.name, b.unit.name} - {"degree"}
        if len(scales) > 1:  # Celsius against Fahrenheit
            return False
    return abs(a.base - b.base) <= 1e-9 * max(1.0, abs(a.base))


def _relative_gap(a: sf.Quantity, b: sf.Quantity) -> float:
    top = max(abs(a.base), abs(b.base))
    return abs(a.base - b.base) / top if top else 0.0


def _only_here(mine: list[Any], theirs: list[Any], same: Any) -> list[Any]:
    """The items of `mine` that no item of `theirs` matches. A value the other text still has, in
    whatever written or spoken form, is not missing (or new) when it is said fewer (or more)
    times; a value left over is reported once, however often it is said."""
    out: list[Any] = []
    for item in mine:
        if any(same(item, t) for t in theirs) or any(same(item, o) for o in out):
            continue
        out.append(item)
    return out


def _compare_quantities(before: list[sf.Quantity], after: list[sf.Quantity]) -> list[Finding]:
    left_b = _only_here(before, after, _same_amount)
    left_a = _only_here(after, before, _same_amount)
    out: list[Finding] = []

    def take(qb: sf.Quantity, pool: list[sf.Quantity], ok: Any) -> sf.Quantity | None:
        best = None
        for qa in pool:
            if ok(qb, qa) and (best is None or _relative_gap(qb, qa) < _relative_gap(qb, best)):
                best = qa
        if best is not None:
            pool.remove(best)
        return best

    still: list[sf.Quantity] = []
    for qb in left_b:  # same family: a different value, or the same amount in another system
        qa = take(qb, left_a, lambda x, y: x.family == y.family)
        if qa is None:
            still.append(qb)
        elif (
            qb.unit is not None
            and qa.unit is not None
            and qb.unit.name != qa.unit.name
            and qb.family != "temperature"  # 20 °C and 20 °F are different, not converted
            and _relative_gap(qb, qa) <= sf.CONVERSION_TOLERANCE
        ):
            out.append(
                Finding(
                    "number", "changed", UNDETERMINED, qb.text, qa.text, "converted or rounded?"
                )
            )
        else:
            out.append(Finding("number", "changed", SUSPECTED, qb.text, qa.text, "value differs"))
    rest_b: list[sf.Quantity] = []
    for qb in still:  # the same number with a unit on one side only
        qa = take(
            qb,
            left_a,
            lambda x, y: (x.unit is None) != (y.unit is None) and abs(x.value - y.value) < 1e-9,
        )
        if qa is None:
            rest_b.append(qb)
        else:
            out.append(
                Finding(
                    "number",
                    "changed",
                    UNDETERMINED,
                    qb.text,
                    qa.text,
                    "unit missing on one side",
                )
            )
    out += [Finding("number", "disappeared", SUSPECTED, q.text, None) for q in rest_b]
    out += [Finding("number", "appeared", SUSPECTED, None, q.text) for q in left_a]
    return out


def _compare_covered(kind: str, before: list[Any], after: list[Any], same: Any) -> list[Finding]:
    """Times and dates: an item is fine when some item on the other side is the same one."""
    left_b = [b for b in before if not any(same(b, a) for a in after)]
    left_a = [a for a in after if not any(same(b, a) for b in before)]
    out: list[Finding] = []
    for b, a in zip(left_b, left_a, strict=False):
        out.append(Finding(kind, "changed", SUSPECTED, b.text, a.text, "different value"))
    paired = min(len(left_b), len(left_a))
    out += [Finding(kind, "disappeared", SUSPECTED, b.text, None) for b in left_b[paired:]]
    out += [Finding(kind, "appeared", SUSPECTED, None, a.text) for a in left_a[paired:]]
    return out


def _same_code(a: str, b: str) -> bool:
    """Equal digits, or one is the other with a country or area code in front."""
    short, long_ = sorted((a, b), key=len)
    return long_.endswith(short) and len(short) >= MIN_CODE_DIGITS


def _compare_codes(before: list[tuple[str, str]], after: list[tuple[str, str]]) -> list[Finding]:
    def same(x: tuple[str, str], y: tuple[str, str]) -> bool:
        return _same_code(x[0], y[0])

    left_b = _only_here(before, after, same)
    left_a = _only_here(after, before, same)
    out: list[Finding] = []
    for digits, text in left_b:
        same_len = next((i for i, (d, _) in enumerate(left_a) if len(d) == len(digits)), None)
        if same_len is None:
            out.append(Finding("code", "disappeared", SUSPECTED, text, None))
        else:
            out.append(
                Finding(
                    "code", "changed", SUSPECTED, text, left_a.pop(same_len)[1], "digits differ"
                )
            )
    out += [Finding("code", "appeared", SUSPECTED, None, text) for _, text in left_a]
    return out


def _cues_match(a: Cue, b: Cue, b_early: bool, a_early: bool) -> bool:
    if a.answer or b.answer:
        # a bare "No." matches a negation in the other answer's first two sentences
        return (a.answer and b_early) or (b.answer and a_early) or (a.answer and b.answer)
    if not a.stems or not b.stems:
        return not a.stems and not b.stems
    shared = len(a.stems & b.stems)
    return shared > 0 and shared / min(len(a.stems), len(b.stems)) >= MIN_SHARED_RATIO


def _unmatched(mine: list[Cue], theirs: list[Cue], mine_early: bool, theirs_early: bool):
    return [
        c
        for c in mine
        if not any(
            _cues_match(c, o, theirs_early and o.sentence < 2, mine_early and c.sentence < 2)
            for o in theirs
        )
    ]


def _judge_cue(cue: Cue, other: Facts, change: str) -> tuple[str, str]:
    """(status, note) for a negation or condition with no counterpart in `other`."""
    if cue.kind == "negation":
        # A word like "avoid" or "keep" in a sentence about the same thing may be the same
        # instruction in other words; but not when it is the very word that was negated.
        reworded = [
            sent
            for sent, markers in other.negative_sentences
            if cue.stems & sent and markers - cue.stems
        ]
        if reworded:
            return UNDETERMINED, "a negative meaning in other words (avoid, only, keep ...)?"
        if change == "disappeared":
            kept = cue.stems & other.stems
            note = "the same words are there without the negation" if kept else "the words are gone"
            return SUSPECTED, note
        return SUSPECTED, "the other text has no such negation"
    present = len(cue.stems & other.stems) / len(cue.stems)
    if present >= PRESENT_RATIO:
        return UNDETERMINED, "the words remain, no longer as a condition (reworded?)"
    return (
        SUSPECTED,
        "the condition's words are gone" if change == "disappeared" else "a new condition",
    )


def _compare_cues(kind: str, mine: Facts, theirs: Facts) -> list[Finding]:
    a_items = mine.negations if kind == "negation" else mine.conditions
    b_items = theirs.negations if kind == "negation" else theirs.conditions
    out: list[Finding] = []
    for cue in _unmatched(a_items, b_items, True, True):
        status, note = _judge_cue(cue, theirs, "disappeared")
        out.append(Finding(kind, "disappeared", status, cue.text, None, note))
    for cue in _unmatched(b_items, a_items, True, True):
        status, note = _judge_cue(cue, mine, "appeared")
        out.append(Finding(kind, "appeared", status, None, cue.text, note))
    return out


# --- links, and the facts of a quote ------------------------------------------------------

_LINK_END = ".,;:!?)]}>'\""


def links(text: str) -> list[str]:
    """The web addresses and email addresses in a text, lower case and without the scheme, in
    order of appearance and without repeats. They are not facts for the guard: a voice agent
    should not read them out, so a lost or added link is reported apart."""
    found: dict[str, None] = {}
    for m in sorted((*_URL.finditer(text), *_EMAIL.finditer(text)), key=lambda m: m.start()):
        link = m.group().strip(_LINK_END).lower()
        link = re.sub(r"^(?:https?://)?(?:www\.)?", "", link).rstrip("/")
        if link:
            found.setdefault(link)
    return list(found)


def compare_links(before: str, after: str) -> dict[str, list[str]]:
    """Links that the rewrite dropped or added (`removed`, `added`)."""
    b, a = links(before), links(after)
    return {"removed": [x for x in b if x not in a], "added": [x for x in a if x not in b]}


def has_link(text: str) -> bool:
    return bool(_URL.search(text) or _EMAIL.search(text))


def _facts_missing_from(mine: Facts, theirs: Facts) -> list[str] | None:
    """The numbers, quantities, times, dates and codes of `mine` that `theirs` lacks in any
    form (None when `mine` has none of them). Written and spoken forms agree."""
    values = len(mine.quantities) + len(mine.times) + len(mine.dates) + len(mine.codes)
    if not values:
        return None
    out = [
        q.text for q in mine.quantities if not any(_same_amount(q, o) for o in theirs.quantities)
    ]
    out += [t.text for t in mine.times if not any(sf.same_time(t, o) for o in theirs.times)]
    out += [d.text for d in mine.dates if not any(sf.same_date(d, o) for o in theirs.dates)]
    out += [
        text
        for digits, text in mine.codes
        if not any(_same_code(digits, o) for o, _ in theirs.codes)
    ]
    return out


def quote_in_text(quote: str, text: str) -> str | None:
    """Is everything a quote says also in `text`, perhaps worded or written differently?

    "values": its numbers, quantities, times, dates and codes are there in some form and the
    words around them too ("5 km" and "five kilometers away"); "words": it holds no value and
    all its content words are there. A negation or a condition in the quote is never taken as
    covered, nor is a quote with a value or word that the text lacks. None: not covered."""
    q, t = extract(quote), extract(text)
    if q.negations or q.conditions:
        return None
    gone = _facts_missing_from(q, t)
    if gone:
        return None
    if not q.rest_stems <= t.stems:
        return None
    if gone is not None:
        return "values"
    return "words" if q.rest_stems else None


def quotes_equivalent(quote_a: str, quote_b: str) -> str | None:
    """Do two quotes say the same, whichever way their values are written? "values" when both
    hold the same numbers, quantities, times, dates and codes and the same words around them;
    "words" when neither holds a value and the words are the same. A negation or condition
    in one and not the other, a value on one side only, or any other word makes them differ."""
    a, b = extract(quote_a), extract(quote_b)
    if bool(a.negations) != bool(b.negations) or bool(a.conditions) != bool(b.conditions):
        return None
    if a.rest_stems != b.rest_stems:
        return None
    gone_a, gone_b = _facts_missing_from(a, b), _facts_missing_from(b, a)
    if gone_a is None and gone_b is None:
        return "words" if a.rest_stems else None
    if gone_a is None or gone_b is None or gone_a or gone_b:
        return None
    return "values"


def same_text(before: str, after: str) -> bool:
    """Equal up to whitespace: nothing to compare."""
    return " ".join(before.split()) == " ".join(after.split())


def compare_text(before: str, after: str) -> GuardResult:
    """The facts that differ between two versions of an answer (see the module docstring)."""
    if same_text(before, after):
        return GuardResult(IDENTICAL)
    fb, fa = extract(before), extract(after)
    findings: list[Finding] = []
    findings += _compare_quantities(fb.quantities, fa.quantities)
    findings += _compare_covered("time", fb.times, fa.times, sf.same_time)
    findings += _compare_covered("date", fb.dates, fa.dates, sf.same_date)
    findings += _compare_codes(fb.codes, fa.codes)
    findings += _compare_cues("negation", fb, fa)
    findings += _compare_cues("condition", fb, fa)
    if any(f.status == SUSPECTED for f in findings):
        status = SUSPECTED
    elif findings:
        status = UNDETERMINED
    else:
        status = OK
    return GuardResult(status, tuple(findings))
