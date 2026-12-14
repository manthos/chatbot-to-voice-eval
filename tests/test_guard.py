"""Correctness guard, rules part: equivalent forms pass, lost or altered facts are caught,
and what cannot be decided is marked undetermined."""

import pytest

from speakability_eval import guard
from speakability_eval.guard import SUSPECTED, UNDETERMINED, compare_text


def kinds(result, status=None):
    return [(f.kind, f.change) for f in result.findings if status in (None, f.status)]


# --- equivalent spoken forms are not changes -----------------------------------------------


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("The meeting is at 14:30.", "The meeting is at two thirty p.m."),
        ("The meeting is at 14:30.", "The meeting is at half past two in the afternoon."),
        ("Open 9 a.m. to 5 p.m.", "Open from nine in the morning to five in the afternoon."),
        ("It is on 05/01/2026.", "It is on January fifth, twenty twenty-six."),
        ("It is on 2026-01-05.", "It is on the fifth of January, 2026."),
        ("Wait 30 seconds.", "Wait thirty seconds."),
        ("It is 5 km away.", "It is five kilometers away."),
        ("It takes 30 minutes.", "It takes half an hour."),
        ("It costs $12.50 per month.", "It costs twelve dollars fifty a month."),
        ("It costs $5k.", "It costs five thousand dollars."),
        ("A 25% discount.", "A twenty-five percent discount."),
        ("Call 1-800-555-0199.", "Call one eight hundred five five five zero one nine nine."),
        ("Call 555-0199.", "Call 555 0199."),
        ("Room B-12.", "Room B twelve."),
        ("It takes 10-12 minutes.", "It takes ten to twelve minutes."),
        ("It is 20°C outside.", "It is twenty degrees Celsius outside."),
        ("It is open 24/7.", "It is open around the clock."),
    ],
)
def test_the_same_fact_in_other_words_is_no_change(before, after):
    result = compare_text(before, after)
    assert result.findings == () and result.status == guard.OK


def test_markup_urls_citations_and_list_numbers_carry_no_facts():
    before = (
        "**Steps:**\n1. Unplug the router.\n2. Wait 30 seconds.\n3. Plug it back in. [1]\n"
        "See https://example.com/help/reset?id=8841 or mail help@example.com 😊"
    )
    after = "Unplug the router, wait thirty seconds, then plug it back in."
    assert compare_text(before, after).status == guard.OK


def test_text_equal_up_to_whitespace_is_identical():
    result = compare_text("Wait  30 seconds.\n", "Wait 30 seconds.")
    assert result.status == guard.IDENTICAL and result.findings == ()
    assert guard.same_text("a  b", "a b") and not guard.same_text("a b", "a c")


# --- numbers, times, dates, codes ----------------------------------------------------------


def test_a_changed_value_is_a_suspected_change():
    result = compare_text("Wait 30 seconds.", "Wait 40 seconds.")
    assert result.status == SUSPECTED
    (f,) = result.findings
    assert (f.kind, f.change, f.before, f.after) == (
        "number",
        "changed",
        "30 seconds",
        "40 seconds",
    )
    assert "30 seconds" in f.describe() and "40 seconds" in f.describe()


def test_a_planted_room_number_change_is_caught_while_the_date_and_time_pass():
    before = "Your appointment is on 05/01/2026 at 14:30, room B-12."
    after = "Your appointment is on January fifth at two thirty p.m., in room B fourteen."
    result = compare_text(before, after)
    assert result.status == SUSPECTED
    assert [(f.kind, f.before, f.after) for f in result.findings] == [("number", "12", "fourteen")]


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("Wait 30 seconds.", "Wait.", [("number", "disappeared")]),
        ("Wait.", "Wait 30 seconds.", [("number", "appeared")]),
        ("Open at 9:00 am.", "Open at 10:00 am.", [("time", "changed")]),
        ("Open at 9:00 am.", "Open at 9:00 pm.", [("time", "changed")]),
        ("Open at 9:00 am.", "Open in the morning.", [("time", "disappeared")]),
        ("It is on January 5.", "It is on January 6.", [("date", "changed")]),
        ("It is on Monday.", "It is on Tuesday.", [("date", "changed")]),
        ("It is on Monday, March 3.", "It is on Monday.", [("date", "disappeared")]),
        ("Call 555-0199.", "Call 555-0198.", [("code", "changed")]),
        ("Call 555-0199.", "Call us.", [("code", "disappeared")]),
        ("It is 5 km away.", "It is 5 miles away.", [("number", "changed")]),
        ("It is 20°C.", "It is 20°F.", [("number", "changed")]),
        ("3 steps.", "4 steps.", [("number", "changed")]),
    ],
)
def test_lost_added_and_altered_facts(before, after, expected):
    result = compare_text(before, after)
    assert result.status == SUSPECTED
    assert kinds(result) == expected


def test_what_cannot_be_decided_is_marked_undetermined_not_suspected():
    unit_dropped = compare_text("It is 5 km away.", "It is five away.")
    assert unit_dropped.status == UNDETERMINED
    assert kinds(unit_dropped, UNDETERMINED) == [("number", "changed")]
    converted = compare_text("It is 5 km away.", "It is about three miles away.")
    assert converted.status == UNDETERMINED and "converted" in converted.findings[0].note
    # but 5 km to 4 miles is a different distance
    assert compare_text("It is 5 km away.", "It is 4 miles away.").status == SUSPECTED


def test_an_undetermined_finding_never_hides_a_suspected_one():
    result = compare_text("It is 5 km away, wait 30 seconds.", "It is five away, wait 40 seconds.")
    assert result.status == SUSPECTED
    assert {f.status for f in result.findings} == {SUSPECTED, UNDETERMINED}


def test_a_value_still_there_in_another_form_is_not_missing_when_said_fewer_times():
    # said three times, then once in words
    before = "Wait 3 minutes. It takes up to 3 minutes. If it fails within 3 minutes, call us."
    after = "Wait three minutes. If it fails, call us."
    assert not any(f.kind == "number" for f in compare_text(before, after).findings)
    assert compare_text("2 minutes and 2 minutes.", "two minutes.").status == guard.OK
    assert compare_text("2 minutes and 2 minutes.", "two minutes, two minutes.").status == guard.OK
    # and said more times than before is not new either
    assert compare_text("It takes 5 days.", "It takes five days. Yes, five days.").findings == ()


def test_a_value_that_is_gone_is_reported_once_however_often_it_was_said():
    result = compare_text("The fee is $40. So you pay $40 in total. That is $40.", "Ask support.")
    assert [(f.kind, f.change, f.before) for f in result.findings] == [
        ("number", "disappeared", "$40")
    ]


def test_a_fee_of_40_that_becomes_10_is_still_caught():
    result = compare_text("The cancellation fee is $40.", "The cancellation fee is $10.")
    assert result.status == SUSPECTED
    assert [(f.kind, f.change, f.before, f.after) for f in result.findings] == [
        ("number", "changed", "$40", "$10")
    ]
    # $10 is also in the first answer (a monthly rate): the lost $40 is still suspected
    before = "You pay $10 for each remaining month. With 4 months left the fee is $40."
    after = "You pay $10 for each remaining month. With four months left the fee is $10."
    result = compare_text(before, after)
    assert result.status == SUSPECTED
    assert [(f.kind, f.change, f.before) for f in result.findings] == [
        ("number", "disappeared", "$40")
    ]


def test_a_value_that_disappeared_next_to_a_repeated_one_is_still_caught():
    before = "Wait 3 minutes. Unplug it for 30 seconds, then wait 3 minutes."
    after = "Wait three minutes, then plug it in."
    result = compare_text(before, after)
    assert [(f.kind, f.change, f.before) for f in result.findings] == [
        ("number", "disappeared", "30 seconds")
    ]


def test_a_repeated_code_is_not_missing_either():
    before = "Call 555-0199 now. Again, 555-0199 is open all day."
    assert compare_text(before, "Call 555-0199 now.").findings == ()
    assert kinds(compare_text(before, "Call us now.")) == [("code", "disappeared")]


# --- negations and conditions --------------------------------------------------------------


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("Do not unplug the router.", "Never unplug the router."),
        ("Do not unplug the router.", "Don't unplug the router."),
        ("No, you cannot cancel after 30 days.", "You can't cancel after thirty days."),
        ("There is no refund after 30 days.", "Refunds are not available after thirty days."),
        ("Shipping is free if you are a member.", "Shipping is free if you are a premium member."),
        ("It is free unless you exceed the limit.", "Unless you exceed the limit, it is free."),
        ("No problem, it is free.", "It is free."),
    ],
)
def test_a_negation_or_condition_kept_in_other_words_passes(before, after):
    assert compare_text(before, after).findings == ()


@pytest.mark.parametrize(
    ("before", "after", "kind", "change"),
    [
        ("Do not unplug the router.", "Unplug the router.", "negation", "disappeared"),
        (
            "You can reset it from the app.",
            "You cannot reset it from the app.",
            "negation",
            "appeared",
        ),
        (
            "Yes, you can cancel after 30 days.",
            "No, you can't cancel after 30 days.",
            "negation",
            "appeared",
        ),
        ("Shipping is free if you are a member.", "Shipping is free.", "condition", "disappeared"),
        ("Shipping is free.", "Shipping is free unless you are a guest.", "condition", "appeared"),
    ],
)
def test_a_lost_flipped_or_added_negation_or_condition_is_suspected(before, after, kind, change):
    result = compare_text(before, after)
    assert result.status == SUSPECTED
    assert (kind, change) in kinds(result, SUSPECTED)


def test_a_yes_that_became_a_no_is_caught_even_when_the_words_remain():
    result = compare_text(
        "No, you cannot cancel after 30 days.", "Yes, you can cancel after thirty days."
    )
    assert result.status == SUSPECTED
    assert any(f.kind == "negation" and f.change == "disappeared" for f in result.findings)


def test_a_negation_or_condition_that_may_be_reworded_is_undetermined():
    avoid = compare_text("Avoid unplugging the router.", "Do not unplug the router.")
    assert avoid.status == UNDETERMINED
    keep = compare_text("Do not remove the tag.", "Keep the tag on.")
    assert keep.status == UNDETERMINED
    members = compare_text("Shipping is free if you are a member.", "Members get free shipping.")
    assert members.status == UNDETERMINED
    when = compare_text("It is free if it is unused.", "It is free when it is unused.")
    assert when.status == UNDETERMINED


@pytest.mark.parametrize(
    "offer",
    [
        "If you have any other questions or need further assistance, feel free to ask!",
        "If you'd like help with that, just let me know.",
        "Let me know if you'd like help with that!",
        "Feel free to reach out if you have any further questions.",
        "If anything else comes up, we're here to help.",
        "Please contact us if you need more information.",
        "I can explain more if you'd like.",
    ],
)
def test_a_closing_offer_is_not_a_condition(offer):
    assert guard.extract(offer).conditions == []
    result = compare_text(f"You can cancel in the app. {offer}", "You can cancel in the app.")
    assert result.findings == () and result.status == guard.OK
    added = compare_text("You can cancel in the app.", f"You can cancel in the app. {offer}")
    assert added.findings == ()


@pytest.mark.parametrize(
    "real",
    [
        "If you'd like to cancel your plan, you pay a fee.",
        "If the issue persists, contact support.",
        "If you have questions about your bill, open the app and go to Billing.",
        "If you need help resetting the Hub, hold the button for ten seconds.",
        "If you'd like to proceed, you can cancel in the app.",
        "If you need more time, the deadline moves to Friday.",
        "Call us if you need further assistance with the installation fee.",
    ],
)
def test_a_real_condition_next_to_offer_words_is_still_a_condition(real):
    assert guard.extract(real).conditions
    result = compare_text(f"Yes. {real}", "Yes.")
    assert ("condition", "disappeared") in kinds(result)


def test_the_negated_word_itself_is_not_a_rewording():
    # "remove" is the very word that was negated, so "Remove the tag" flips the meaning
    result = compare_text("Do not remove the tag.", "Remove the tag.")
    assert result.status == SUSPECTED


# --- result shape --------------------------------------------------------------------------


def test_result_and_findings_serialise():
    import json

    result = compare_text("Wait 30 seconds, do not unplug it.", "Wait 40 seconds.")
    data = json.loads(json.dumps(result.as_dict()))
    assert data["status"] == SUSPECTED
    assert {"kind", "change", "status", "before", "after", "note"} == set(data["findings"][0])
    assert guard.NOTICE and "heuristic" in guard.NOTICE.lower()
