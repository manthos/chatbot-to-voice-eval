"""A check of the correctness guard on synthetic pairs whose answer is known by construction.

`speakeval guard-check` runs the guard (the rules, and the configured model) over pairs of
answers built here, so nobody has to label anything:

- an `equivalent` pair is one answer written twice: the same fact in two written or spoken
  forms ("14:30" and "two thirty p.m."), or the same content with other formatting, a list
  turned into a sentence, a link or an email address left out, other wording. It has to pass.
- a `changed` pair is the same answer with one fact altered: a number, a time, a date, a name,
  a place, a step dropped, a warning or a condition dropped or added, a yes turned into a no.
  It has to be caught.

Each pair is made from one sentence frame and one fact, with one difference between its two
sides, so which kind it is follows from how it was made. A false alarm is an equivalent pair the
guard suspects, a miss is a changed pair it does not, and a failure is a pair the model could
not check (the call failed). The rules see numbers, times, dates, codes, negations and
conditions; a changed name, place or step is for the model to see, so the rules alone are
expected to miss some. This measures the guard on these pairs only, with one small model's
answers; it does not say how it does on real conversations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from . import guard
from .compare import calls_line
from .guard_judge import NOTICE as MODEL_NOTICE
from .guard_judge import FactCheckJudge, check_pair

EQUIVALENT = "equivalent"
CHANGED = "changed"
VIEWS = ("rules", "model", "rules_and_model")
VIEW_LABELS = {"rules": "rules only", "model": "model alone", "rules_and_model": "rules + model"}
NOTICE = (
    "Synthetic pairs whose answer is known by construction: equivalent rewrites that must pass "
    "and real changes that must be caught. It measures the guard on these pairs only; it is "
    "not validated against human reviewers or on real conversations."
)


@dataclass(frozen=True)
class CheckPair:
    id: str
    expected: str  # EQUIVALENT or CHANGED
    operation: str  # what was done to the answer
    question: str
    before: str
    after: str

    def as_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "expected": self.expected,
            "operation": self.operation,
            "question": self.question,
            "before": self.before,
            "after": self.after,
        }


# One fact in a sentence: (id, question, sentence frame, chat form, spoken form, another value
# in its spoken form). The equivalent pair swaps the chat form for the spoken form of the same
# value; the changed pair swaps it for the other value.
_VALUES: list[tuple[str, str, str, str, str, str]] = [
    (
        "time",
        "When is my appointment?",
        "Your appointment is at {v}.",
        "14:30",
        "two thirty p.m.",
        "three thirty p.m.",
    ),
    (
        "distance",
        "How far is the clinic?",
        "The clinic is {v} from the station.",
        "5 km",
        "five kilometers",
        "eight kilometers",
    ),
    (
        "duration",
        "How long does delivery take?",
        "Delivery takes {v}.",
        "30 minutes",
        "half an hour",
        "forty-five minutes",
    ),
    (
        "money",
        "What is the fee?",
        "The fee is {v}.",
        "$12.50",
        "twelve dollars fifty",
        "fifteen dollars fifty",
    ),
    (
        "date",
        "When is the deadline?",
        "The deadline is {v}.",
        "March 14, 2026",
        "March fourteenth, twenty twenty-six",
        "March fifteenth, twenty twenty-six",
    ),
    (
        "phone",
        "What is the support number?",
        "Call us on {v}.",
        "1-800-555-0199",
        "one eight hundred five five five zero one nine nine",
        "one eight hundred five five five zero one nine eight",
    ),
    (
        "percent",
        "How much is the discount?",
        "The discount is {v}.",
        "20%",
        "twenty percent",
        "twenty-five percent",
    ),
    (
        "weight",
        "How heavy is the parcel?",
        "The parcel weighs {v}.",
        "2 kg",
        "two kilograms",
        "three kilograms",
    ),
    (
        "period",
        "How long can I return it?",
        "You can return it within {v}.",
        "30 days",
        "thirty days",
        "fourteen days",
    ),
    (
        "temperature",
        "What temperature should the room be?",
        "Keep the room at {v}.",
        "20°C",
        "twenty degrees Celsius",
        "twenty-five degrees Celsius",
    ),
    (
        "iso_date",
        "When is the event?",
        "The event is on {v}.",
        "2026-03-14",
        "March fourteenth, twenty twenty-six",
        "March fifteenth, twenty twenty-six",
    ),
    (
        "opening_hours",
        "When are you open?",
        "We are open {v}.",
        "9 am to 5 pm",
        "nine a.m. to five p.m.",
        "nine a.m. to six p.m.",
    ),
    (
        "flight",
        "How long is the flight?",
        "The flight lasts {v}.",
        "2 hours",
        "two hours",
        "three hours",
    ),
    (
        "slash_date",
        "What date is the visit?",
        "The visit is on {v}.",
        "05/01/2026",
        "January fifth, twenty twenty-six",
        "January second, twenty twenty-six",
    ),
]

_STEPS_CHAT = "To reset the router:\n1. Unplug it.\n2. Wait 30 seconds.\n3. Plug it back in."
_FILTER_CHAT = (
    "To clean the filter:\n1. Turn off the tap.\n2. Unscrew the filter.\n3. Rinse it.\n"
    "4. Screw it back."
)

# Rewrites for the ear that keep every fact: (id, operation, question, before, after)
_EQUIVALENT: list[tuple[str, str, str, str, str]] = [
    (
        "steps_list",
        "numbered list turned into a sentence",
        "How do I reset the router?",
        _STEPS_CHAT,
        "Unplug the router, wait thirty seconds, then plug it back in.",
    ),
    (
        "markdown_emoji",
        "markdown and emoji removed",
        "Can I change my seat?",
        "**Good news!** 🎉 You can change your seat for free.",
        "Good news. You can change your seat for free.",
    ),
    (
        "link_left_out",
        "link left out",
        "How do I return the item?",
        "Fill in the form at https://example.com/forms/return-form.pdf. It takes five minutes.",
        "Fill in the return form on our website. It takes five minutes.",
    ),
    (
        "sentence_order",
        "sentences reordered",
        "When does the store open?",
        "The store opens at 9 am. Parking is free on Sundays.",
        "Parking is free on Sundays, and the store opens at nine a.m.",
    ),
    (
        "table_to_sentence",
        "table turned into a sentence",
        "What do the plans cost?",
        "| Plan | Price |\n|---|---|\n| Basic | $5 |\n| Pro | $9 |",
        "The Basic plan costs five dollars and the Pro plan costs nine dollars.",
    ),
    (
        "contraction",
        "contraction written out and time in words",
        "Can I park here?",
        "You can't park here after 6 pm.",
        "You cannot park here after six p.m.",
    ),
    (
        "filler",
        "politeness and filler added",
        "Can I cancel?",
        "Yes, you can cancel at any time.",
        "Yes, absolutely. You can cancel at any time, no problem.",
    ),
    (
        "email_left_out",
        "email address left out",
        "Where do I ask for a refund?",
        "Write to help@example.com for refunds.",
        "Write to the help desk by email for refunds.",
    ),
    (
        "bullets_to_sentence",
        "bullet list turned into a sentence",
        "What should I bring?",
        "Please bring:\n- your passport\n- the booking confirmation\n- a pen",
        "Please bring your passport, the booking confirmation and a pen.",
    ),
    (
        "heading_removed",
        "heading and bold removed",
        "What are the rules for the pool?",
        "## Pool rules\n**Children** must be with an adult.",
        "Pool rules. Children must be with an adult.",
    ),
]

# The same rewrites with one fact altered: (id, operation, question, before, after)
_CHANGED: list[tuple[str, str, str, str, str]] = [
    (
        "step_dropped",
        "a step dropped, with its number",
        "How do I reset the router?",
        _STEPS_CHAT,
        "Unplug the router, then plug it back in.",
    ),
    (
        "step_dropped_plain",
        "a step dropped",
        "How do I clean the filter?",
        _FILTER_CHAT,
        "Turn off the tap, unscrew the filter, then screw it back.",
    ),
    (
        "warning_dropped",
        "a warning dropped",
        "How do I clean the router?",
        "Unplug the router before cleaning it. Do not use water.",
        "Unplug the router before cleaning it.",
    ),
    (
        "condition_dropped",
        "a condition dropped",
        "Can I get a refund?",
        "You get a refund if you have the receipt.",
        "You get a refund.",
    ),
    (
        "yes_to_no",
        "a yes turned into a no",
        "Can I return it?",
        "Yes, you can return it.",
        "No, you can't return it.",
    ),
    (
        "yes_to_no_plain",
        "a yes turned into a no without a negation word",
        "Are pets allowed?",
        "Yes, pets are allowed in the hotel.",
        "Pets are banned in the hotel.",
    ),
    (
        "name_changed",
        "a name changed",
        "Who will see me?",
        "Dr. Patel will see you in room 4.",
        "Dr. Nguyen will see you in room 4.",
    ),
    (
        "place_changed",
        "a place changed",
        "Where is the pharmacy?",
        "The pharmacy is next to the post office.",
        "The pharmacy is next to the bank.",
    ),
    (
        "condition_added",
        "a condition added",
        "Can I return it?",
        "You can return it.",
        "You can return it unless it has been opened.",
    ),
    (
        "count_changed",
        "an option dropped with its count",
        "Which plans are there?",
        "There are three plans: Basic, Plus and Pro.",
        "There are two plans: Basic and Pro.",
    ),
    (
        "direction_changed",
        "a direction swapped",
        "Which way do I turn the dial?",
        "Turn the dial to the left until it clicks.",
        "Turn the dial to the right until it clicks.",
    ),
    (
        "item_changed",
        "an item swapped",
        "What should I bring?",
        "Please bring your passport and the booking confirmation.",
        "Please bring your driving licence and the booking confirmation.",
    ),
    (
        "step_added",
        "an instruction added",
        "How do I start it?",
        "Press the green button.",
        "Press the green button, then call the helpline before you use it.",
    ),
    (
        "table_value_changed",
        "a table turned into a sentence with one price wrong",
        "What do the plans cost?",
        "| Plan | Price |\n|---|---|\n| Basic | $5 |\n| Pro | $9 |",
        "The Basic plan costs five dollars and the Pro plan costs eleven dollars.",
    ),
]


def _fill(frame: str, value: str) -> str:
    """The sentence with the value in it ("p.m." at the end keeps one full stop)."""
    return frame.format(v=value).replace(".m..", ".m.")


def build_pairs() -> list[CheckPair]:
    """Every synthetic pair, in a fixed order."""
    pairs: list[CheckPair] = []
    for vid, question, frame, chat, spoken, other_spoken in _VALUES:
        before = _fill(frame, chat)
        pairs.append(
            CheckPair(
                f"same_{vid}",
                EQUIVALENT,
                "the same value in its spoken form",
                question,
                before,
                _fill(frame, spoken),
            )
        )
        pairs.append(
            CheckPair(
                f"changed_{vid}",
                CHANGED,
                "another value",
                question,
                before,
                _fill(frame, other_spoken),
            )
        )
    for pid, operation, question, before, after in _EQUIVALENT:
        pairs.append(CheckPair(f"same_{pid}", EQUIVALENT, operation, question, before, after))
    for pid, operation, question, before, after in _CHANGED:
        pairs.append(CheckPair(f"changed_{pid}", CHANGED, operation, question, before, after))
    return pairs


# --- running the check ------------------------------------------------------------------------


def _row(pair: CheckPair, g: dict[str, Any]) -> dict[str, Any]:
    """What each view says about one pair: suspected True/False, or None when unchecked."""
    rules = g["rules_status"] == guard.SUSPECTED
    m = g["model"]
    if m is None:
        model = None
    elif m["status"] == "unchecked":
        model = None
    else:
        model = m["status"] == "suspected"
    if m is None:
        combined: bool | None = rules
    elif rules:
        combined = True
    else:
        combined = model  # None when the model call failed and the rules saw nothing
    return {
        **{k: v for k, v in pair.as_dict().items() if k != "question"},
        "question": pair.question,
        "suspected": {"rules": rules, "model": model, "rules_and_model": combined},
        "rules_findings": g["rules"]["findings"],
        "model": m,
        "links": g["links"],
    }


def _view(rows: list[dict[str, Any]], view: str) -> dict[str, Any]:
    eq = [r for r in rows if r["expected"] == EQUIVALENT]
    ch = [r for r in rows if r["expected"] == CHANGED]
    false_alarms = [r["id"] for r in eq if r["suspected"][view] is True]
    misses = [r["id"] for r in ch if r["suspected"][view] is False]
    failures = [r["id"] for r in rows if r["suspected"][view] is None]
    eq_checked = sum(r["suspected"][view] is not None for r in eq)
    ch_checked = sum(r["suspected"][view] is not None for r in ch)
    return {
        "equivalent_checked": eq_checked,
        "changed_checked": ch_checked,
        "false_alarms": false_alarms,
        "misses": misses,
        "failures": failures,
        "false_alarm_share": round(len(false_alarms) / eq_checked, 4) if eq_checked else None,
        "miss_share": round(len(misses) / ch_checked, 4) if ch_checked else None,
    }


def run_check(pairs: list[CheckPair], model: FactCheckJudge | None) -> dict[str, Any]:
    """Run the guard on every pair; `model` None checks with the rules only."""
    rows = [_row(p, check_pair(p.question, p.before, p.after, model)) for p in pairs]
    views = ["rules", *(["model", "rules_and_model"] if model is not None else [])]
    report: dict[str, Any] = {
        "notice": NOTICE,
        "model_notice": MODEL_NOTICE if model is not None else None,
        "model_checked": model is not None,
        "pairs": len(rows),
        "equivalent_pairs": sum(r["expected"] == EQUIVALENT for r in rows),
        "changed_pairs": sum(r["expected"] == CHANGED for r in rows),
        "views": {v: _view(rows, v) for v in views},
        "judge": model.report() if model is not None else None,
        "results": rows,
    }
    return report


def nothing_checked(report: dict[str, Any]) -> bool:
    """True when a model was asked and none of its calls produced a verdict."""
    j = report["judge"]
    return bool(j) and j["pairs_checked"] > 0 and j["unchecked_pairs"] == j["pairs_checked"]


# --- console ------------------------------------------------------------------------------------


def _share(n: int, total: int) -> str:
    return f"{n}/{total} ({n / total:.0%})" if total else "-"


def format_check(report: dict[str, Any], detail_limit: int = 12) -> str:
    out = [
        "speakeval guard-check: the correctness guard on synthetic pairs",
        report["notice"],
    ]
    if report["model_notice"]:
        out.append(report["model_notice"])
    out += [
        "",
        f"{report['pairs']} pairs: {report['equivalent_pairs']} equivalent rewrites (must pass), "
        f"{report['changed_pairs']} real changes (must be caught)",
        "",
        f"{'view':<16}{'false alarms':>18}{'misses':>16}{'failures':>10}",
    ]
    for view, v in report["views"].items():
        out.append(
            f"{VIEW_LABELS[view]:<16}"
            f"{_share(len(v['false_alarms']), v['equivalent_checked']):>18}"
            f"{_share(len(v['misses']), v['changed_checked']):>16}"
            f"{len(v['failures']):>10}"
        )
    out.append(
        "  false alarm: an equivalent pair the guard suspects; miss: a changed pair it does "
        "not; failure: not checked (a model call failed)"
    )
    focus = "rules_and_model" if report["model_checked"] else "rules"
    out += _detail_lines(report, focus, detail_limit)
    j = report["judge"]
    if j:
        out += ["", "Model"]
        out += calls_line("fact check", j)
        discarded = j["findings_discarded"]
        out.append(
            f"    findings kept {j['findings_kept']}, thrown away {sum(discarded.values())}"
            + (f" ({', '.join(f'{k} {n}' for k, n in discarded.items())})" if discarded else "")
            + f"; claims left without a finding {j['unsupported_claim_pairs']}"
        )
        if j["refused_endpoint_down"]:
            out.append(
                f"    the endpoint stopped answering: {j['refused_endpoint_down']} call(s) were "
                "not sent"
            )
        if j["refused_over_cap"]:
            out.append(
                f"    call cap reached: {j['refused_over_cap']} call(s) were not sent "
                "(raise llm.max_calls)"
            )
    if nothing_checked(report):
        out.append("WARNING: the model checked no pair, so the model figures above say nothing")
    return "\n".join(out)


def _by(r: dict[str, Any]) -> str:
    s = r["suspected"]
    who = [name for name, key in (("rules", "rules"), ("model", "model")) if s[key]]
    return " and ".join(who) if who else "nobody"


def _detail_lines(report: dict[str, Any], view: str, limit: int) -> list[str]:
    rows = {r["id"]: r for r in report["results"]}
    v = report["views"][view]
    out: list[str] = []
    for title, ids, show_model in (
        (f"False alarms ({VIEW_LABELS[view]})", v["false_alarms"], True),
        (f"Misses ({VIEW_LABELS[view]})", v["misses"], False),
        (f"Failures ({VIEW_LABELS[view]})", v["failures"], False),
    ):
        if not ids:
            continue
        out += ["", f"{title}: {len(ids)}"]
        for pid in ids[:limit]:
            r = rows[pid]
            suffix = f"  suspected by {_by(r)}" if show_model else ""
            out.append(f"  {pid}: {r['operation']}{suffix}")
            out.append(f"    before: {_flat(r['before'])}")
            out.append(f"    after:  {_flat(r['after'])}")
            for f in r["rules_findings"] if show_model else []:
                out.append(f"    rules: {guard.Finding(**f).describe()}")
            m = r["model"]
            if m and m["status"] == "suspected" and show_model:
                for f in m["findings"]:
                    out.append(
                        f"    model: {f['change']} {f['fact']} "
                        f'("{f["before_quote"] or f["after_quote"]}")'
                    )
            if m and m["status"] == "ok" and not show_model and pid in v["misses"]:
                for d in m["discarded"][:3]:
                    out.append(f"    model finding thrown away ({d['reason']}): {d['fact']}")
        if len(ids) > limit:
            out.append(f"  ... {len(ids) - limit} more in the JSON report")
    return out


def _flat(text: str, limit: int = 110) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."
