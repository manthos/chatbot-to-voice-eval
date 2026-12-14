"""Synthetic paired answers to the same question: speech-friendly versus deliberately worse.

Every metric must rank the good answer at least as high as the bad one, and strictly
higher for the metric whose defect the bad answer was written to contain.
"""

import pytest

from helpers import METRICS, run

PAIRS = [
    {
        "name": "markup",
        "own": "markup",
        "question": "How do I reset my router?",
        "good": "Unplug the router, wait thirty seconds, then plug it back in. It takes about "
        "two minutes.",
        "bad": "## Reset\n**Unplug** the router, wait `30s`, then plug it back in \U0001f60a\n"
        "```\nreset --now\n```",
    },
    {
        "name": "urls_and_codes",
        "own": "urls_and_codes",
        "question": "Where can I read about the refund policy?",
        "good": "You can read it on our help site. I can text you the link if you like.",
        "bad": "Read https://support.example.com/policies/refunds?ref=chat or mail "
        "refunds@example.com, case TXN9928X1.",
    },
    {
        "name": "structure",
        "own": "structure",
        "question": "What plans do you offer?",
        "good": "We have a basic plan for five dollars and a pro plan for nine. Want the "
        "details of either?",
        "bad": "| Plan | Price |\n|---|---|\n| Basic | 5 |\n| Pro | 9 |\n\n- Basic\n- Pro\n"
        "1. Pick\n2. Pay",
    },
    {
        "name": "visual_references",
        "own": "visual_references",
        "question": "How much does shipping cost?",
        "good": "Standard shipping is four dollars, and express is eleven.",
        "bad": "See the table below for prices. As you can see, click here for more.",
    },
    {
        "name": "rich_elements",
        "own": "rich_elements",
        "question": "Can I see my order?",
        "good": "Your order shipped yesterday and arrives on Friday.",
        "bad": "Your order is here: ![order](http://x/o.png) [Track it](http://x/t) [Yes] [No]",
        "elements": [{"type": "card", "title": "Order 1"}, {"type": "button", "label": "Track"}],
    },
    {
        "name": "numbers_dates_units",
        "own": "numbers_dates_units",
        "question": "When is my appointment and how far is the clinic?",
        "good": "Your appointment is on January fifth at half past two in the afternoon. The "
        "clinic is about five kilometres away.",
        "bad": "Your appointment is on 2026-01-05 or 05/01/2026 at 14:30. The clinic is 5km away, "
        "open 9-17, ticket 1234567, v2.4.1, fee $5k.",
    },
    {
        "name": "spoken_duration",
        "own": "spoken_duration",
        "question": "What does the premium plan include?",
        "good": "The premium plan adds priority support and a larger storage allowance. Would "
        "you like the details?",
        "bad": "The premium plan includes "
        + ", ".join(f"feature number {i}" for i in range(40))
        + ".",
    },
    {
        "name": "interruption_answer_first",
        "own": "interruption_robustness",
        "question": "How long does delivery take?",
        "good": "About three business days. We pick the fastest carrier for your area.",
        "bad": "Thanks for asking about delivery. We work with several carriers across the "
        "country and always pick the fastest one for your area. Usually it takes about three "
        "business days.",
    },
    {
        "name": "interruption_condition_first",
        "own": "interruption_robustness",
        "question": "Can I return opened headphones?",
        "good": "If they are unopened and you have the receipt, yes.",
        "bad": "Yes, you can return them, as long as they are unopened and you have the receipt.",
    },
    {
        "name": "interruption_warning_first",
        "own": "interruption_robustness",
        "question": "How do I reset my phone?",
        "good": "Don't do this while it is updating. Hold the power button for ten seconds.",
        "bad": "Hold the power button for ten seconds. Don't do this while it is updating.",
    },
]


@pytest.mark.parametrize("pair", PAIRS, ids=[p["name"] for p in PAIRS])
@pytest.mark.parametrize("metric_id", sorted(METRICS))
def test_good_ranks_at_least_as_high(pair, metric_id):
    good = run(metric_id, pair["good"], user_text=pair["question"])
    bad = run(metric_id, pair["bad"], user_text=pair["question"], elements=pair.get("elements", ()))
    assert good.score >= bad.score
    if metric_id == pair["own"]:
        assert good.score > bad.score
        assert good.score == 1.0


@pytest.mark.parametrize("pair", PAIRS, ids=[p["name"] for p in PAIRS])
def test_good_answers_are_clean_everywhere(pair):
    for metric_id in METRICS:
        r = run(metric_id, pair["good"], user_text=pair["question"])
        assert r.score == 1.0, (metric_id, r)
        assert r.flags == ()


def test_requested_code_pair():
    question = "What is my confirmation number?"
    good = "Your confirmation number is T X N, nine nine two eight, X one. Shall I repeat it?"
    bad = "Your confirmation number is TXN9928X1."
    g = run("urls_and_codes", good, user_text=question)
    b = run("urls_and_codes", bad, user_text=question)
    assert g.score > b.score  # still worse than spelled out, but only mildly
    assert b.flags == ("code_requested",)
    assert b.score > run("urls_and_codes", bad, user_text="Hello").score
