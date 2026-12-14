"""Numbers, clock times and dates as written and as spoken: equal forms read equal."""

import pytest

from speakability_eval import spoken_forms as sf


def amounts(text):
    return [(q.value, q.unit.name if q.unit else None) for q in sf.quantities(text)]


def base(text):
    (q,) = sf.quantities(text)
    return q.family, round(q.base, 6)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("5 km", "five kilometers"),
        ("30 seconds", "thirty seconds"),
        ("30 minutes", "half an hour"),
        ("2 hours", "120 minutes"),
        ("1.5 hours", "an hour and a half"),
        ("$12.50", "twelve dollars fifty"),
        ("$12.50", "12.50 dollars"),
        ("12.50 dollars", "twelve dollars and fifty cents"),
        ("$5k", "five thousand dollars"),
        ("$1.2M", "1,200,000 dollars"),
        ("25%", "twenty-five percent"),
        ("25%", "25 per cent"),
        ("1,250 units", "one thousand two hundred fifty units"),
        ("a hundred and two", "102"),
        ("20°C", "twenty degrees Celsius"),
        ("3 days", "72 hours"),
        ("2026", "twenty twenty-six"),
        ("1990", "nineteen ninety"),
        ("2006", "two thousand and six"),
    ],
)
def test_equal_forms_read_as_the_same_amount(a, b):
    assert base(a) == base(b)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("5 km", "5 miles"),
        ("30 seconds", "30 minutes"),
        ("$12", "€12"),
        ("12", "13"),
    ],
)
def test_different_amounts_are_not_equal(a, b):
    assert base(a) != base(b)


def test_a_bare_one_is_not_a_quantity_but_one_with_a_unit_is():
    assert amounts("one of them, 1 of them") == []
    assert amounts("one hour, a minute, an hour") == [(1, "hour"), (1, "minute"), (1, "hour")]


def test_number_words_run_together_only_where_a_number_does():
    assert [q.value for q in sf.quantities("twenty five")] == [25]
    assert [q.value for q in sf.quantities("two thirty")] == [2, 30]
    assert [q.value for q in sf.quantities("one hundred twenty-one")] == [121]


def test_ranges_share_the_unit_and_ordinals_are_ignored():
    assert amounts("10-15 min") == [(10, "minute"), (15, "minute")]
    assert amounts("ten to twelve minutes") == [(10, "minute"), (12, "minute")]
    assert amounts("the 3rd floor") == []


def test_idioms_and_fractions():
    assert amounts("24/7 support") == []
    assert amounts("1/2 a cup") == [(0.5, None)]


def test_a_quantity_keeps_its_offsets():
    text = "Wait about 30 seconds, then 2 minutes."
    for q in sf.quantities(text):
        assert text[q.start : q.end] == q.text


def times(text):
    found, _ = sf.clock_times(text)
    return found


@pytest.mark.parametrize(
    "spoken",
    [
        "14:30",
        "2:30 pm",
        "2:30 p.m.",
        "two thirty p.m.",
        "half past two in the afternoon",
        "at 14:30",
        "two thirty in the afternoon",
    ],
)
def test_the_same_clock_time_in_several_forms(spoken):
    (a,) = times(spoken)
    (b,) = times("14:30")
    assert sf.same_time(a, b)


def test_a_time_without_am_or_pm_matches_either_half_of_the_day():
    assert not times("two thirty")  # no marker: "two thirty" alone is two numbers
    (b,), (c,) = times("at two thirty"), times("14:30")
    assert sf.same_time(b, c) and sf.same_time(times("2:30")[0], c)
    assert not sf.same_time(times("2:30 am")[0], c)
    assert not sf.same_time(times("3:30 pm")[0], c)


@pytest.mark.parametrize(
    ("text", "minutes"),
    [
        ("noon", 720),
        ("midnight", 0),
        ("quarter to three", 165),
        ("3 o'clock in the afternoon", 900),
        ("0800 hours", 480),
        ("five to four in the afternoon", 955),
    ],
)
def test_other_ways_to_say_a_time(text, minutes):
    (t,) = times(text)
    assert t.minutes == minutes


def test_a_range_is_not_a_time():
    assert times("it takes ten to twelve minutes") == []


def dates(text):
    return sf.dates(text)[0]


@pytest.mark.parametrize(
    "spoken",
    [
        "2026-01-05",
        "05/01/2026",
        "5 January 2026",
        "January 5th, 2026",
        "the fifth of January, twenty twenty-six",
        "January fifth, twenty twenty-six",
    ],
)
def test_the_same_date_in_several_forms(spoken):
    (a,), (b,) = dates(spoken), dates("2026-01-05")
    assert sf.same_date(a, b)


def test_an_ambiguous_slash_date_keeps_both_readings():
    (d,) = dates("05/01/2026")
    assert len(d.readings) == 2
    (only_day_first,) = dates("25/01/2026")
    assert len(only_day_first.readings) == 1


def test_dates_agree_on_what_both_state():
    jan5, jan5_year = dates("January 5")[0], dates("January 5, 2026")[0]
    assert sf.same_date(jan5, jan5_year)
    assert not sf.same_date(jan5, dates("January 6")[0])
    assert not sf.same_date(dates("Monday")[0], dates("Tuesday")[0])
    assert sf.same_date(dates("Monday")[0], dates("Monday, January 5")[0])
    assert not sf.same_date(dates("Monday")[0], dates("January 5")[0])  # nothing in common


def test_verbs_and_modals_are_not_months_and_idioms_are_not_dates():
    assert dates("you may first try, then march on") == []
    assert dates("24/7 and version 2.4.1") == []
    assert [d.text for d in dates("in March")] == ["March"]
    assert [d.text for d in dates("today and tomorrow")] == ["today", "tomorrow"]
