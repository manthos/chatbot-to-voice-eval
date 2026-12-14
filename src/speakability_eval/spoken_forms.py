"""Read numbers, quantities, clock times and dates the way they are written or spoken.

The correctness guard (`guard.py`) uses this to tell "14:30" from "two thirty p.m." (same
time) and "5 km" from "five kilometers" (same quantity), and a changed value from a reworded
one. Everything here is a heuristic over English text:

- numbers: digits ("1,250", "3.5"), number words ("twenty-five", "a hundred and two",
  "twenty twenty-six" as a year), scales (thousand, million, `5k`), percent, money
  ("$12.50", "twelve dollars fifty") and quantities with units that convert within one
  system (minutes and hours, metres and kilometres, ounces and pounds);
- times: "14:30", "2:30 pm", "two thirty p.m.", "half past two", "noon"; a time with no am/pm
  matches the same clock time of either half of the day;
- dates: ISO, slash and dotted dates (ambiguous ones keep both readings), "January 5th",
  "5 January 2026", "the fifth of January", weekdays, a lone capitalised month name,
  today/tomorrow/yesterday. A date with no year matches the same date of any year.

An unreadable form is simply not found; it is never guessed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# --- number words --------------------------------------------------------------------------

ONES = {
    w: i
    for i, w in enumerate(
        ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    )
}
TEENS = {
    w: 10 + i
    for i, w in enumerate(
        [
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
        ]
    )
}
TENS = {
    w: 20 + 10 * i
    for i, w in enumerate(
        ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    )
}
SCALES = {"hundred": 100, "thousand": 10**3, "million": 10**6, "billion": 10**9}
ORDINAL_WORDS = {
    w: i
    for i, w in enumerate(
        [
            "first",
            "second",
            "third",
            "fourth",
            "fifth",
            "sixth",
            "seventh",
            "eighth",
            "ninth",
            "tenth",
            "eleventh",
            "twelfth",
            "thirteenth",
            "fourteenth",
            "fifteenth",
            "sixteenth",
            "seventeenth",
            "eighteenth",
            "nineteenth",
            "twentieth",
            "twenty-first",
            "twenty-second",
            "twenty-third",
            "twenty-fourth",
            "twenty-fifth",
            "twenty-sixth",
            "twenty-seventh",
            "twenty-eighth",
            "twenty-ninth",
            "thirtieth",
            "thirty-first",
        ],
        start=1,
    )
}
NUMBER_WORDS = {**ONES, **TEENS, **TENS, **SCALES}
_NUM_ALT = "|".join(sorted(NUMBER_WORDS, key=len, reverse=True))
_ORD_ALT = "|".join(sorted(ORDINAL_WORDS, key=len, reverse=True))


def is_number_word(word: str) -> bool:
    return word in NUMBER_WORDS


def parse_number_words(words: list[str]) -> list[float]:
    """The numbers in a run of number words: "twenty five" is one number, "two thirty" is two
    ("two", "thirty"), "twenty twenty" is two (read as a year by the caller). `and` is allowed
    only between a hundred or a scale and what follows, and is dropped by the caller."""
    out: list[float] = []
    total = chunk = 0
    last = None  # ones, teens, tens, hundred, scale
    started = False

    def flush() -> None:
        nonlocal total, chunk, last, started
        if started:
            out.append(float(total + chunk))
        total = chunk = 0
        last = None
        started = False

    for w in words:
        if w in ONES:
            v = ONES[w]
            if last in ("ones", "teens") or (last == "tens" and v == 0) or (last and v == 0):
                flush()
            chunk += v
            last = "ones"
        elif w in TEENS:
            if last in ("ones", "teens", "tens"):
                flush()
            chunk += TEENS[w]
            last = "teens"
        elif w in TENS:
            if last in ("ones", "teens", "tens"):
                flush()
            chunk += TENS[w]
            last = "tens"
        elif w == "hundred":
            if last == "hundred" or (last == "scale" and chunk == 0):
                flush()
            chunk = (chunk or 1) * 100 if chunk < 100 else chunk * 100
            last = "hundred"
        else:  # thousand, million, billion
            if last == "scale" and chunk == 0:
                flush()
            total += (chunk or 1) * SCALES[w]
            chunk = 0
            last = "scale"
        started = True
    flush()
    return _years(out)


def _years(values: list[float]) -> list[float]:
    """Join "twenty" + "twenty-six" (20, 26) into the year 2026 and "nineteen ninety" likewise."""
    out: list[float] = []
    i = 0
    while i < len(values):
        a = values[i]
        if i + 1 < len(values) and a in (19, 20) and 10 <= values[i + 1] <= 99:
            out.append(a * 100 + values[i + 1])
            i += 2
        else:
            out.append(a)
            i += 1
    return out


_NUMBER_RUN = re.compile(
    rf"\b(?:{_NUM_ALT})(?:(?:[\s-]+(?:and\s+)?|(?<=hundred)\s+and\s+)(?:{_NUM_ALT}))*\b", re.I
)


def number_word_value(text: str) -> float | None:
    """The single number a phrase of number words spells ("twenty-six" -> 26), or None."""
    words = re.findall(r"[a-z]+", text.lower())
    if not words or any(w not in NUMBER_WORDS and w != "and" for w in words):
        return None
    values = parse_number_words([w for w in words if w != "and"])
    return values[0] if len(values) == 1 else None


# --- units ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Unit:
    name: str  # canonical, singular
    family: str  # units of one family convert into each other
    factor: float  # how many base units one of these is
    article: bool = False  # "a minute", "an hour" read as one


def _units() -> dict[str, Unit]:
    table: dict[str, Unit] = {}

    def add(family: str, name: str, factor: float, words: str, article: bool = False) -> None:
        u = Unit(name, family, factor, article)
        for w in words.split():
            table[w] = u

    add("time", "second", 1, "second seconds sec secs")
    add("time", "minute", 60, "minute minutes min mins", True)
    add("time", "hour", 3600, "hour hours hr hrs", True)
    add("time", "day", 86400, "day days")
    add("time", "week", 604800, "week weeks")
    add("month", "month", 1, "month months")
    add("year", "year", 1, "year years yr yrs")
    add("length", "millimetre", 0.001, "mm millimeter millimeters millimetre millimetres")
    add("length", "centimetre", 0.01, "cm centimeter centimeters centimetre centimetres")
    add("length", "metre", 1, "meter meters metre metres")
    add("length", "kilometre", 1000, "km kilometer kilometers kilometre kilometres", True)
    add("length", "inch", 0.0254, "inch inches")
    add("length", "foot", 0.3048, "ft foot feet")
    add("length", "yard", 0.9144, "yd yds yard yards")
    add("length", "mile", 1609.344, "mi mile miles", True)
    add("mass", "gram", 1, "gram grams")
    add("mass", "kilogram", 1000, "kg kgs kilogram kilograms kilo kilos")
    add("mass", "milligram", 0.001, "mg milligram milligrams")
    add("mass", "pound", 453.592, "lb lbs pound pounds")
    add("mass", "ounce", 28.3495, "oz ounce ounces")
    add("volume", "millilitre", 1, "ml milliliter milliliters millilitre millilitres")
    add("volume", "litre", 1000, "l liter liters litre litres")
    add("volume", "gallon", 3785.41, "gallon gallons gal")
    add("volume", "cup", 236.588, "cup cups")
    add("volume", "tablespoon", 14.7868, "tbsp tablespoon tablespoons")
    add("volume", "teaspoon", 4.92892, "tsp teaspoon teaspoons")
    add("data", "kilobyte", 1e3, "kb kilobyte kilobytes")
    add("data", "megabyte", 1e6, "mb megabyte megabytes")
    add("data", "gigabyte", 1e9, "gb gigabyte gigabytes")
    add("data", "terabyte", 1e12, "tb terabyte terabytes")
    add("speed", "mph", 0.44704, "mph")
    add("speed", "kph", 0.277778, "kph kmh")
    add("usd", "dollar", 1, "dollar dollars usd bucks")
    add("usd", "cent", 0.01, "cent cents")
    add("eur", "euro", 1, "euro euros eur")
    add("gbp", "pound sterling", 1, "gbp")
    add("percent", "percent", 1, "percent")
    return table


UNITS = _units()
SYMBOL_UNITS = {
    "%": UNITS["percent"],
    "$": UNITS["usd"],
    "€": UNITS["eur"],
    "£": UNITS["gbp"],
}
# Conversions between systems are only trusted this far (relative difference) as "the same
# amount, converted"; anything further apart is a different value.
CONVERSION_TOLERANCE = 0.1

# --- tokens --------------------------------------------------------------------------------

_TOKEN = re.compile(
    r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|[A-Za-z]+(?:'[A-Za-z]+)?|[$€£%°]"
    r"|[-–—]"
)


@dataclass(frozen=True)
class Quantity:
    value: float
    unit: Unit | None  # None: a bare count
    text: str
    start: int
    end: int

    @property
    def base(self) -> float:
        return self.value * (self.unit.factor if self.unit else 1.0)

    @property
    def family(self) -> str:
        return self.unit.family if self.unit else ""


@dataclass
class _Tok:
    text: str
    start: int
    end: int
    low: str = field(init=False)

    def __post_init__(self) -> None:
        self.low = self.text.lower()

    @property
    def is_number(self) -> bool:
        return self.text[0].isdigit()


def _number_value(text: str) -> float:
    return float(text.replace(",", ""))


_FIXED_PHRASES = [
    # "half an hour", "an hour and a half"
    (
        re.compile(r"\bhalf\s+an?\s+(hour|minute|day|week|month|year)\b", re.I),
        lambda m: (0.5, UNITS[m.group(1).lower()]),
    ),
    (
        re.compile(r"\b(?:an?|one)\s+(hour|minute|day|week|month|year)\s+and\s+a\s+half\b", re.I),
        lambda m: (1.5, UNITS[m.group(1).lower()]),
    ),
    (re.compile(r"\btwice\b", re.I), lambda m: (2.0, None)),
    # "1/2" is one quantity, not a 1 and a 2; "24/7" is an idiom, not a number
    (re.compile(r"(?<![\d/])24/7(?![\d/])"), lambda m: None),
    (
        re.compile(r"(?<![\d/.])(\d{1,2})/(\d{1,2})(?![\d/])"),
        lambda m: (int(m.group(1)) / int(m.group(2)), None) if int(m.group(2)) else None,
    ),
]


def quantities(text: str) -> list[Quantity]:
    """Numbers and quantities in `text`, in reading order. A bare 1 or "one" is not reported
    (it is mostly a pronoun or an article)."""
    out: list[Quantity] = []
    masked = list(text)

    def blank(start: int, end: int) -> None:
        for i in range(start, end):
            masked[i] = " "

    for pattern, make in _FIXED_PHRASES:
        for m in pattern.finditer("".join(masked)):
            made = make(m)
            if made is not None:
                out.append(Quantity(made[0], made[1], m.group(), m.start(), m.end()))
            blank(m.start(), m.end())
    toks = [
        _Tok(m.group(), m.start(), m.end())
        for m in _TOKEN.finditer("".join(masked).replace("’", "'"))
    ]
    i = 0
    while i < len(toks):
        q, i = _read(toks, i, text)
        if q is not None:
            out.append(q)
    out.sort(key=lambda q: q.start)
    return _share_range_units(_cents(_drop_ones(out)), toks, text)


def _drop_ones(items: list[Quantity]) -> list[Quantity]:
    return [q for q in items if not (q.unit is None and q.value == 1)]


def _glued(a: _Tok, b: _Tok) -> bool:
    return a.end == b.start


def _read(toks: list[_Tok], i: int, text: str) -> tuple[Quantity | None, int]:
    t = toks[i]
    nxt = toks[i + 1] if i + 1 < len(toks) else None
    # currency symbol before a number: $12.50, $5k, $1.2M
    if t.text in SYMBOL_UNITS and t.text != "%" and nxt is not None and nxt.is_number:
        q, j = _read_number(toks, i + 1, text, SYMBOL_UNITS[t.text])
        if q is not None:
            return Quantity(q.value, q.unit, text[t.start : q.end], t.start, q.end), j
        return None, i + 1
    if t.is_number:
        # a trailing ordinal suffix ("3rd") is not a quantity
        if nxt is not None and _glued(t, nxt) and nxt.low in {"st", "nd", "rd", "th"}:
            return None, i + 2
        return _read_number(toks, i, text, None)
    if t.low in NUMBER_WORDS:
        return _read_words(toks, i, text)
    if t.low in ("a", "an") and nxt is not None:
        unit = UNITS.get(nxt.low)
        if unit is not None and unit.article:
            return Quantity(1.0, unit, text[t.start : nxt.end], t.start, nxt.end), i + 2
    return None, i + 1


_SCALE_SUFFIX = {"k": 10**3}


def _read_number(
    toks: list[_Tok], i: int, text: str, unit: Unit | None
) -> tuple[Quantity | None, int]:
    t = toks[i]
    value = _number_value(t.text)
    end = t.end
    j = i + 1
    nxt = toks[j] if j < len(toks) else None
    if nxt is not None:
        if nxt.low in ("thousand", "million", "billion", "hundred"):
            value *= SCALES[nxt.low]
            end, j = nxt.end, j + 1
        elif _glued(t, nxt) and nxt.low in _SCALE_SUFFIX:
            value *= _SCALE_SUFFIX[nxt.low]
            end, j = nxt.end, j + 1
        elif _glued(t, nxt) and nxt.text in ("M", "bn") and unit is not None:
            value *= 10**6 if nxt.text == "M" else 10**9
            end, j = nxt.end, j + 1
    if unit is None:
        unit, end, j = _read_unit(toks, j, end)
    return Quantity(value, unit, text[t.start : end], t.start, end), j


def _read_unit(toks: list[_Tok], j: int, end: int) -> tuple[Unit | None, int, int]:
    """The unit right after a number, possibly after one hyphen ("30-minute")."""
    k = j
    if k < len(toks) and toks[k].text in "-–" and _glued_to_end(toks[k], end):
        k += 1
    if k >= len(toks):
        return None, end, j
    t = toks[k]
    if t.text in SYMBOL_UNITS:
        return SYMBOL_UNITS[t.text], t.end, k + 1
    if t.low == "per" and k + 1 < len(toks) and toks[k + 1].low == "cent":
        return UNITS["percent"], toks[k + 1].end, k + 2
    if t.text == "°":  # 20°C, 70°F
        after = toks[k + 1] if k + 1 < len(toks) else None
        if after is not None and after.low in ("c", "f") and _glued(t, after):
            return Unit(f"degree {after.low}", "temperature", 1), after.end, k + 2
        return Unit("degree", "temperature", 1), t.end, k + 1
    if t.low == "degrees":
        after = toks[k + 1] if k + 1 < len(toks) else None
        if after is not None and after.low in ("celsius", "fahrenheit"):
            return Unit(f"degree {after.low[0]}", "temperature", 1), after.end, k + 2
        return Unit("degree", "temperature", 1), t.end, k + 1
    unit = UNITS.get(t.low)
    if unit is not None and (len(t.low) > 1 or t.low == "l"):
        return unit, t.end, k + 1
    return None, end, j


def _glued_to_end(tok: _Tok, end: int) -> bool:
    return tok.start == end


def _read_words(toks: list[_Tok], i: int, text: str) -> tuple[Quantity | None, int]:
    """The first number of a run of number words (hyphens, and `and` inside hundreds, allowed),
    with the unit that follows it. The caller continues after it, so the rest of the run
    ("two thirty": the thirty) is read as the next number."""
    j = i
    words: list[str] = []
    where: list[int] = []  # token index of each word
    while j < len(toks):
        w = toks[j].low
        if w in NUMBER_WORDS:
            words.append(w)
            where.append(j)
            j += 1
        elif toks[j].text in "-\u2013" and words and j + 1 < len(toks):
            if toks[j + 1].low not in NUMBER_WORDS:
                break
            j += 1
        elif (
            w == "and"
            and words[-1:] != []
            and words[-1] in ("hundred", "thousand", "million", "billion")
            and j + 1 < len(toks)
            and toks[j + 1].low in {**ONES, **TEENS, **TENS}
        ):
            j += 1
        else:
            break
    used = _tokens_for_first(words)
    first = parse_number_words(words[:used])[0]
    last = where[used - 1]
    unit, end, nxt = _read_unit(toks, last + 1, toks[last].end)
    return Quantity(first, unit, text[toks[i].start : end], toks[i].start, end), nxt


def _tokens_for_first(words: list[str]) -> int:
    """How many of `words` make up the first number parse_number_words returns."""
    full = parse_number_words(words)
    if len(full) == 1:
        return len(words)
    for n in range(1, len(words) + 1):
        head = parse_number_words(words[:n])
        if head and len(head) == 1 and parse_number_words(words[n:]) == full[1:]:
            return n
        if head == full[:1] and parse_number_words(words[n:]) == full[1:]:
            return n
    return len(words)


def _cents(items: list[Quantity]) -> list[Quantity]:
    """ "twelve dollars fifty" / "twelve dollars and fifty cents": fold the cents into the sum."""
    out: list[Quantity] = []
    skip = False
    for idx, q in enumerate(items):
        if skip:
            skip = False
            continue
        nxt = items[idx + 1] if idx + 1 < len(items) else None
        if (
            q.unit is not None
            and q.unit.name == "dollar"
            and nxt is not None
            and (
                (nxt.unit is not None and nxt.unit.name == "cent" and nxt.value < 100)
                or (nxt.unit is None and 10 <= nxt.value <= 99 and nxt.text[0].isalpha())
            )
            and nxt.start - q.end <= 6
        ):
            out.append(Quantity(q.value + nxt.value / 100, q.unit, q.text, q.start, nxt.end))
            skip = True
        else:
            out.append(q)
    return out


def _share_range_units(items: list[Quantity], toks: list[_Tok], text: str) -> list[Quantity]:
    """ "10 to 15 minutes", "10-15 min": the first number takes the unit of the second."""
    out = list(items)
    for idx in range(len(out) - 1):
        a, b = out[idx], out[idx + 1]
        if a.unit is None and b.unit is not None:
            between = text[a.end : b.start].strip().lower()
            if between in ("-", "–", "—", "to", "or", "and"):
                out[idx] = Quantity(a.value, b.unit, a.text, a.start, a.end)
    return out


# --- clock times ---------------------------------------------------------------------------

_MERIDIEM = r"(?P<mer>a\.?\s?m\.?|p\.?\s?m\.?)"
_PART_OF_DAY = r"(?P<part>in the (?:morning|afternoon|evening)|at night)"
_HOUR_WORD = "|".join(w for w in [*ONES, *TEENS] if 1 <= {**ONES, **TEENS}[w] <= 12)
_MIN_WORD = (
    r"(?:oh[\s-]+(?:one|two|three|four|five|six|seven|eight|nine)"
    r"|(?:twenty|thirty|forty|fifty)(?:[\s-]+(?:one|two|three|four|five|six|seven|eight|nine))?"
    r"|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)"
)

_TIME_PATTERNS = [
    re.compile(rf"\b(?P<h>\d{{1,2}}):(?P<m>\d{{2}})(?::\d{{2}})?\s*(?:{_MERIDIEM})?", re.I),
    re.compile(rf"\b(?P<h>\d{{1,2}})\s*{_MERIDIEM}(?![a-z])", re.I),
    re.compile(rf"\b(?P<h>\d{{1,2}})\s*o'?clock\b(?:\s+{_PART_OF_DAY})?", re.I),
    re.compile(r"\b(?P<h>[01]\d|2[0-3])(?P<m>[0-5]\d)\s*hours\b", re.I),
    # "half past two", "quarter to three", "twenty past four"
    re.compile(
        rf"\b(?P<rel>half|quarter|five|ten|twenty(?:[\s-]five)?)\s+(?P<dir>past|after|to|of)\s+"
        rf"(?P<hw>{_HOUR_WORD})\b(?:\s*{_MERIDIEM}|\s+{_PART_OF_DAY})?",
        re.I,
    ),
    # "two thirty p.m.", "three o'clock in the afternoon", "at two thirty"
    re.compile(
        rf"\b(?P<hw>{_HOUR_WORD})(?:[\s-]+(?P<mw>{_MIN_WORD}))?\s*"
        rf"(?:{_MERIDIEM}|(?:o'?clock\s*)?{_PART_OF_DAY}|o'?clock)",
        re.I,
    ),
    re.compile(rf"\bat\s+(?P<hw>{_HOUR_WORD})[\s-]+(?P<mw>{_MIN_WORD})\b", re.I),
    re.compile(r"\b(?P<fixed>noon|midnight)\b", re.I),
]


@dataclass(frozen=True)
class ClockTime:
    minutes: int  # since midnight; ambiguous times are 0..719 plus the half they were given
    definite: bool  # False: no am/pm was said, so either half of the day fits
    text: str
    start: int
    end: int


def _word_minutes(word: str) -> int:
    word = re.sub(r"^oh[\s-]+", "", word.lower())
    parts = re.split(r"[\s-]+", word)
    return int(sum(NUMBER_WORDS[p] for p in parts if p in NUMBER_WORDS))


_TIME_PREPOSITION = re.compile(r"\b(?:at|by|until|till|before|around|from|about)\s+$", re.I)
_REL_MINUTES = {"five": 5, "ten": 10, "twenty": 20, "twenty five": 25, "twenty-five": 25}


def clock_times(text: str) -> tuple[list[ClockTime], str]:
    """Clock times in `text` and the text with them blanked out (offsets kept)."""
    found: list[ClockTime] = []
    chars = list(text)
    for pattern in _TIME_PATTERNS:
        for m in pattern.finditer("".join(chars)):
            t = _build_time(m, text)
            if t is None:
                continue
            found.append(t)
            for i in range(m.start(), m.end()):
                chars[i] = " "
    found.sort(key=lambda t: t.start)
    return found, "".join(chars)


def _build_time(m: re.Match[str], original: str) -> ClockTime | None:
    g = m.groupdict()
    fixed = g.get("fixed")
    if fixed:
        minutes = 0 if fixed.lower() == "midnight" else 720
        return ClockTime(minutes, True, m.group(), m.start(), m.end())
    if g.get("rel"):
        hour = {**ONES, **TEENS}[g["hw"].lower()]
        rel = g["rel"].lower().replace("-", " ")
        delta = 30 if rel == "half" else 15 if rel == "quarter" else _REL_MINUTES[rel]
        if g["dir"].lower() in ("to", "of"):
            marked = (
                rel in ("half", "quarter")
                or g.get("mer")
                or g.get("part")
                or _TIME_PREPOSITION.search(original[: m.start()])
            )
            if not marked:  # "ten to twelve minutes" is a range, not a clock time
                return None
            hour, minute = (hour - 1) or 12, 60 - delta
        else:
            minute = delta
        return _finish(hour, minute, g, m)
    if g.get("hw"):
        hour = {**ONES, **TEENS}[g["hw"].lower()]
        minute = _word_minutes(g["mw"]) if g.get("mw") else 0
        return _finish(hour, minute, g, m)
    hour = int(g["h"])
    minute = int(g["m"]) if g.get("m") else 0
    if hour > 24 or minute > 59:
        return None
    return _finish(hour, minute, g, m)


def _finish(hour: int, minute: int, g: dict[str, str | None], m: re.Match[str]) -> ClockTime | None:
    mer = (g.get("mer") or "").lower().replace(".", "").replace(" ", "")
    part = (g.get("part") or "").lower()
    pm = mer == "pm" or any(w in part for w in ("afternoon", "evening", "night"))
    am = mer == "am" or "morning" in part
    definite = False
    if pm or am:
        if hour > 12:
            return None
        hour = hour % 12 + (12 if pm else 0)
        definite = True
    elif hour >= 13 or hour == 0:
        definite = True
    if hour > 24:
        return None
    return ClockTime((hour % 24) * 60 + minute, definite, m.group(), m.start(), m.end())


def same_time(a: ClockTime, b: ClockTime) -> bool:
    """Equal clock times; a time with no am/pm matches either half of the day."""
    if a.definite and b.definite:
        return a.minutes == b.minutes
    return a.minutes % 720 == b.minutes % 720


# --- dates ---------------------------------------------------------------------------------

MONTHS = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]
_MONTH_ABBR = {m[:3]: i for i, m in enumerate(MONTHS, start=1)} | {"sept": 9}
_MONTH_NUM = {m: i for i, m in enumerate(MONTHS, start=1)} | _MONTH_ABBR
_MONTH_ALT = "|".join(sorted([*MONTHS, *(_MONTH_ABBR.keys())], key=len, reverse=True))
_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_RELATIVE = ["today", "tomorrow", "yesterday", "tonight"]
_ONES_1_9 = "|".join(list(ONES)[1:])
_TEENS_TENS = "|".join([*TEENS, *TENS])
_UNDER_100 = rf"(?:{_TEENS_TENS})(?:[\s-]+(?:{_ONES_1_9}))?|(?:{_ONES_1_9})"
_YEAR_WORDS = (
    rf"(?:(?:nineteen|twenty)[\s-]+(?:{_TEENS_TENS})(?:[\s-]+(?:{_ONES_1_9}))?"
    rf"|two\s+thousand(?:\s+(?:and\s+)?(?:{_UNDER_100}))?)"
)
_YEAR = rf"(?P<year>\d{{4}}|{_YEAR_WORDS})"
_DAY_NUM = r"(?P<day>\d{1,2})(?:st|nd|rd|th)?"
_DAY_WORD = rf"(?P<dayw>{_ORD_ALT})"

# (year, month, day, weekday, relative); None = not given
DateFields = tuple["int | None", "int | None", "int | None", "int | None", "str | None"]


@dataclass(frozen=True)
class DateRef:
    readings: tuple[DateFields, ...]  # more than one when "05/01/2026" can be read two ways
    text: str
    start: int
    end: int


def _year_value(raw: str | None) -> int | None:
    if not raw:
        return None
    if raw.isdigit():
        return int(raw)
    words = [w for w in re.split(r"[\s-]+", raw.lower()) if w != "and"]
    values = parse_number_words(words)
    return int(values[0]) if len(values) == 1 and 1900 <= values[0] <= 2100 else None


def _day_value(g: dict[str, str | None]) -> int | None:
    if g.get("day"):
        d = int(g["day"] or 0)
    elif g.get("dayw"):
        d = ORDINAL_WORDS[(g["dayw"] or "").lower()]
    else:
        return None
    return d if 1 <= d <= 31 else None


_DATE_PATTERNS = [
    re.compile(r"\b(?P<year>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})\b"),
    re.compile(r"\b(?P<a>\d{1,2})[/.](?P<b>\d{1,2})[/.](?P<y>\d{4}|\d{2})\b"),
    re.compile(
        rf"\b(?P<mon>{_MONTH_ALT})\.?\s+(?:{_DAY_NUM}|{_DAY_WORD})\b(?:\s*,?\s*{_YEAR}\b)?", re.I
    ),
    re.compile(
        rf"\b(?:the\s+)?(?:{_DAY_NUM}|{_DAY_WORD})\s+(?:of\s+)?(?P<mon>{_MONTH_ALT})\b\.?"
        rf"(?:\s*,?\s*{_YEAR}\b)?",
        re.I,
    ),
    re.compile(rf"\b(?P<mon>{_MONTH_ALT})\s+(?P<year>\d{{4}})\b", re.I),
    re.compile(rf"\b(?P<wd>{'|'.join(_WEEKDAYS)})s?\b", re.I),
    re.compile(rf"\b(?P<rel>{'|'.join(_RELATIVE)})\b", re.I),
]
# A lone month: only when capitalised, so the verbs and modals "march" and "may" are left alone
# (May needs a digit next to it, which the patterns above already cover).
_LONE_MONTH = re.compile(
    rf"\b(?P<mon>(?:{'|'.join(m.capitalize() for m in MONTHS if m != 'may')}))\b"
)


def dates(text: str) -> tuple[list[DateRef], str]:
    """Dates in `text` and the text with them blanked out (offsets kept)."""
    found: list[DateRef] = []
    chars = list(text)
    for pattern in [*_DATE_PATTERNS, _LONE_MONTH]:
        for m in pattern.finditer("".join(chars)):
            ref = _build_date(m)
            if ref is None:
                continue
            found.append(ref)
            for i in range(ref.start, ref.end):
                chars[i] = " "
    found.sort(key=lambda r: r.start)
    return found, "".join(chars)


def _build_date(m: re.Match[str]) -> DateRef | None:
    g = m.groupdict()
    start, end = m.start(), m.end()
    readings: list[DateFields]
    if g.get("d") and g.get("m") and g.get("year"):  # ISO
        mo, d = int(g["m"]), int(g["d"])
        if not (1 <= mo <= 12 and 1 <= d <= 31):
            return None
        readings = [(int(g["year"]), mo, d, None, None)]
    elif g.get("a"):
        a, b = int(g["a"]), int(g["b"])
        y = int(g["y"])
        y = y + 2000 if y < 100 else y
        readings = []
        if 1 <= b <= 12 and 1 <= a <= 31:
            readings.append((y, b, a, None, None))  # day first
        if 1 <= a <= 12 and 1 <= b <= 31 and a != b:
            readings.append((y, a, b, None, None))  # month first
        if not readings:
            return None
    elif g.get("wd"):
        readings = [(None, None, None, _WEEKDAYS.index(g["wd"].lower()), None)]
    elif g.get("rel"):
        readings = [(None, None, None, None, g["rel"].lower())]
    elif g.get("mon"):
        raw = g["mon"]
        month = _MONTH_NUM.get(raw.lower().rstrip("."))
        if month is None or (raw.lower() in ("may", "mar", "march") and not raw[0].isupper()):
            return None
        day = _day_value(g)
        if (g.get("day") or g.get("dayw")) and day is None:
            return None
        year = _year_value(g.get("year"))
        readings = [(year, month, day, None, None)]
    else:
        return None
    return DateRef(tuple(readings), m.group(), start, end)


def same_date(a: DateRef, b: DateRef) -> bool:
    """Two dates agree when, on every part both state, the values are equal (and they state at
    least one part in common)."""
    for x in a.readings:
        for y in b.readings:
            shared = [(p, q) for p, q in zip(x, y, strict=True) if p is not None and q is not None]
            if shared and all(p == q for p, q in shared):
                return True
    return False
