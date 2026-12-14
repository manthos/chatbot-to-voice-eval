import pytest

from helpers import evidence_texts, run
from speakability_eval import scoring

ID = "numbers_dates_units"


@pytest.mark.parametrize(
    ("text", "flag", "span"),
    [
        ("We open on 2026-01-05 sharp.", "iso_date", "2026-01-05"),
        ("Sent at 2026-01-05T14:30:00Z.", "iso_date", "2026-01-05T14:30:00Z"),
        ("Due 05/01/2026.", "slash_date", "05/01/2026"),
        ("Due 5/1/26 at the latest.", "slash_date", "5/1/26"),
        ("Due 05.01.2026.", "slash_date", "05.01.2026"),
        ("Due 2026/01/05.", "slash_date", "2026/01/05"),
        ("Meet at 14:30 today.", "time_24h", "14:30"),
        ("Meet at 09:00 sharp.", "time_24h", "09:00"),
        ("Logged at 12:30:15 exactly.", "time_24h", "12:30:15"),
        ("Report at 0800 hours.", "time_24h", "0800 hours"),
        ("It takes 10-15 minutes.", "numeric_range", "10-15"),
        ("Between 2020 - 2024 it grew.", "numeric_range", "2020 - 2024"),
        ("Open 9–17 daily.", "numeric_range", "9–17"),
        ("Open 14:00-15:00 daily.", "numeric_range", "14:00-15:00"),
        ("It is 5km away.", "unit_abbrev", "5km"),
        ("It weighs 3 kg.", "unit_abbrev", "3 kg"),
        ("Latency is 10 ms.", "unit_abbrev", "10 ms"),
        ("You get 2 GB free.", "unit_abbrev", "2 GB"),
        ("Set it to 20°C.", "unit_abbrev", "20°C"),
        ("Cut it to 5m long.", "unit_abbrev", "5m"),
        ("He is 5'11\" tall.", "unit_abbrev", "5'11\""),
        ("Reference 1234567 applies.", "long_number", "1234567"),
        ("It costs 250000 in total.", "long_number", "250000"),
        ("Pay $1000000 now.", "long_number", "1000000"),
        ("Dated 20260105 on file.", "long_number", "20260105"),
        ("Upgrade to version 2.4.1 today.", "version", "2.4.1"),
        ("Upgrade to v3.2 today.", "version", "v3.2"),
        ("Upgrade to 1.2.3-beta today.", "version", "1.2.3-beta"),
        ("It costs $5k.", "currency_shorthand", "$5k"),
        ("Raised $1.2M last year.", "currency_shorthand", "$1.2M"),
        ("Worth €3bn.", "currency_shorthand", "€3bn"),
    ],
)
def test_positive(text, flag, span):
    r = run(ID, text)
    assert r.flags == (flag,)
    assert evidence_texts(r) == [span]
    assert r.score < 1.0
    assert r.suggested_fix


@pytest.mark.parametrize(
    "text",
    [
        "It takes about 3.5 hours.",
        "Everything is 25% off, a 100% refund, or 7.5 percent.",
        "The fee is $12.50, or $1,000,000 for a large account.",
        "In 2026 we served 1,234,567 people and 90210 is a zip code.",
        "Pick 3 to 5 days, 2 weeks, or 40 minutes.",
        "Meet at 9:30, 12:30 or 10:30 am.",
        "It was the 5th of the month in the 1990s, or the 80s.",
        "A 5-year-old, COVID-19, and a 100-year-old house.",
        "Call 555-1234 or 555-123-4567 or 1-800-555-0199.",
        "Python 3.12 is out; the ratio is 3:1, open 24/7, and/or half, 1/2 cup.",
        "There are 5 in the box, a 3D film and 4K video at 1080p.",
        "Dr. Evans said it takes two or three days.",
        "Ten to fifteen minutes, about five kilometres, at half past two.",
    ],
)
def test_false_positive_traps(text):
    r = run(ID, text)
    assert r.score == 1.0, r
    assert r.flags == ()
    assert r.evidence == ()


def test_urls_and_codes_findings_are_not_charged_again():
    text = (
        "See https://example.com/v1.2.3/a-2020-2024/20260105 and order TXN9928X1 or 123456789012."
    )
    assert run("urls_and_codes", text).score < 1.0
    assert run(ID, text).score == 1.0
    mixed = run(ID, "Ticket 123456789012 is for 2026-01-05.")
    assert evidence_texts(mixed) == ["2026-01-05"]  # the identifier is left to urls_and_codes


def test_code_in_markup_is_not_charged_again():
    r = run(ID, "Wait `30s` then run:\n```\nsleep 5km 14:30\n```\nDone.")
    assert r.score == 1.0


def test_one_span_per_defect():
    r = run(ID, "Open 14:00-15:00 on 2026-01-05T14:30:00Z.")
    assert evidence_texts(r) == ["14:00-15:00", "2026-01-05T14:30:00Z"]


def test_evidence_offsets_in_a_longer_turn():
    text = "Your visit is on 05/01/2026,\n\nthen 14:30 in room B-12, 5km away."
    r = run(ID, text)  # run() asserts that every span indexes the text exactly
    assert evidence_texts(r) == ["05/01/2026", "14:30", "5km"]
    assert [s.label for s in r.evidence] == ["slash_date", "time_24h", "unit_abbrev"]
    assert r.evidence[0].start == text.index("05/01/2026")


def test_penalties_and_repeat_cap():
    p = scoring.NUMBERS_PENALTIES
    one = run(ID, "Due 05/01/2026.")
    assert one.score == round(1 - p["slash_date"], 4)
    assert one.score < scoring.DEFAULT_METRIC_THRESHOLD  # one date is enough to flag a turn
    assert run(ID, "It is 5km away.").score > scoring.DEFAULT_METRIC_THRESHOLD
    many = run(ID, " ".join(f"{i}km" for i in range(10, 20)))
    assert many.score == round(1 - scoring.MAX_COUNTED_PER_KEY * p["unit_abbrev"], 4)
    assert len(many.evidence) == 10  # every span is reported, only the first three are charged


def test_not_applied_to_empty_text():
    from helpers import METRICS, make_turn
    from speakability_eval.metrics.base import Context

    turn = make_turn("   ")
    assert not METRICS[ID].applies_to(turn, Context())
