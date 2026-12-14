import pytest

from helpers import run
from speakability_eval import scoring
from speakability_eval.config import ConfigError, RunConfig, parse_config
from speakability_eval.metrics.base import Context, Turn
from speakability_eval.metrics.builtin._key_facts import (
    Extraction,
    FactExtractor,
    RuleFactExtractor,
    classify_question,
)
from speakability_eval.metrics.builtin.interruption_robustness import (
    InterruptionRobustnessMetric,
    InterruptionSettings,
    Timeline,
    cut_points,
    summarize,
)
from speakability_eval.metrics.builtin.spoken_duration import spoken_words
from speakability_eval.runner import format_summary, run_messages
from speakability_eval.schema import Message

ID = "interruption_robustness"


def ir(text, question="", **sub):
    config = {"interruption_robustness": sub} if sub else {}
    return run(ID, text, user_text=question, config=config)


def cuts(text, **kw):
    settings = InterruptionSettings(**kw)
    return cut_points(text, Timeline(text, settings.words_per_minute), settings)


def heard_texts(result, text):
    return [text[: c["heard_end"]] for c in result.details["cuts"]]


def risk_cases(result):
    return {(r["case"], r["severity"]) for c in result.details["cuts"] for r in c["risks"]}


def undetermined_cases(result):
    return {u["case"] for c in result.details["cuts"] for u in c["undetermined"]}


def facts(result, ftype=None):
    return [f for f in result.details["facts"] if ftype is None or f["type"] == ftype]


# --- time line and cut points ---------------------------------------------------------


def test_timeline_reuses_the_spoken_duration_estimate():
    text = "In 2026 we moved. **Prices** rose 25% \U0001f60a and [see](https://x.example/p) more."
    t = Timeline(text, 150)
    assert t.total_words == spoken_words(text)
    assert t.seconds(t.total_words) == run("spoken_duration", text).details["seconds"]
    for start, end, _ in t.units:
        assert "*" not in text[start:end] and "http" not in text[start:end]


def test_cut_kinds():
    text = (
        "Overall, it costs 12 dollars, but you can cancel. Call us first.\n"
        "- Open the app\n- Tap cancel"
    )
    at: dict[str, list[str]] = {}
    for p in cuts(text):
        for k in p.kinds:
            at.setdefault(k, []).append(text[: p.pos])
    assert at["conclusion"] == ["Overall"]
    assert at["first_number"] == ["Overall, it costs 12"]
    assert [x[-10:] for x in at["clause"]] == ["Overall", "12 dollars"]
    assert [x.rsplit(None, 1)[-1] for x in at["sentence"]] == ["cancel", "first", "app"]
    assert [x.rsplit(None, 1)[-1] for x in at["list_item"]] == ["app"]
    assert {"2s", "4s"} <= set(at)
    assert "word" not in at  # off by default


def test_every_cut_kind_position():
    text = "Yes, you can, but call first. Then wait."
    positions = {text[: p.pos] for p in cuts(text, cut_seconds=())}
    assert positions == {"Yes", "Yes, you can", "Yes, you can, but call first"}


def test_cuts_are_snapped_and_end_before_speech_ends():
    text = "Wait here. Then go."
    got = cuts(text, word_boundaries=True)
    assert [text[: c.pos] for c in got] == ["Wait", "Wait here", "Wait here. Then"]
    assert ["word", "sentence"] == list(got[1].kinds) or set(got[1].kinds) == {"sentence", "word"}


def test_configured_kinds_and_seconds():
    text = " ".join(["word"] * 40) + ". Then more."
    only_seconds = cuts(text, cut_kinds=("seconds",), cut_seconds=(2.0,))
    assert len(only_seconds) == 1 and only_seconds[0].kinds == ("2s",)
    assert Timeline(text, 150).words_at(only_seconds[0].pos) == 5  # 2 s at 150 wpm
    assert cuts(text, cut_kinds=("sentence",), cut_seconds=())[0].kinds == ("sentence",)


def test_list_markers_are_not_the_first_number():
    text = "1. Unplug it.\n2. Wait thirty seconds."
    first = [c for c in cuts(text) if "first_number" in c.kinds]
    assert text[: first[0].pos].endswith("Wait thirty")


# --- stop lag -------------------------------------------------------------------------


def test_lag_adds_spoken_words():
    text = "One two three. Four five six seven eight."
    t = Timeline(text, 150)
    cut = text.index(".")
    assert text[: t.heard_end(cut, 0)] == "One two three"
    assert text[: t.heard_end(cut, 2)] == "One two three. Four five"
    assert text[: t.heard_end(cut, 2.9)] == "One two three. Four five"  # whole words only
    assert t.heard_end(cut, 50) == len(text)  # the voice finished before stopping


@pytest.mark.parametrize(("lag", "words"), [(0.0, 0), (0.8, 2), (2.0, 5)])
def test_lag_setting_in_seconds(lag, words):
    assert InterruptionSettings(stop_lag_seconds=lag).lag_words == pytest.approx(words)


def test_lag_changes_what_is_heard():
    text = "Yes, you can return them, as long as they are unopened."
    q = "Can I return them?"
    no_lag = ir(text, q, stop_lag_seconds=0)
    assert heard_texts(no_lag, text)[0] == "Yes"
    long_lag = ir(text, q, stop_lag_seconds=10)
    assert risk_cases(long_lag) == set()  # every cut hears the condition before stopping


# --- direct answers ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "qtype"),
    [
        ("Can I return opened headphones?", "yes_no"),
        ("Thanks! Is the store open on Sunday?", "yes_no"),
        ("How long does delivery take?", "number"),
        ("How much does the plan cost?", "number"),
        ("When is my appointment?", "date"),
        ("What time do you open?", "date"),
        ("Who is my doctor?", "name"),
        ("How do I reset my router?", "open"),
        ("Why is it slow?", "open"),
        ("", "none"),
    ],
)
def test_question_types(question, qtype):
    assert classify_question(question)[0] == qtype


@pytest.mark.parametrize(
    ("question", "answer", "label", "text"),
    [
        ("Can I return them?", "Yes, within thirty days.", "yes_no", "Yes"),
        ("Can I return them?", "If unopened, you can.", "yes_no", "you can"),
        ("Is it open on Sunday?", "It’s closed on Sundays.", "yes_no", "It’s"),
        ("Is the fee waived?", "The fee isn't waived.", "yes_no", "The fee isn't"),
        (
            "How long does it take?",
            "It takes about three business days.",
            "number",
            "about three business days",
        ),
        ("How much is it?", "It's $12 a month.", "number", "$12 a month"),
        ("How much is it?", "It's free for students.", "number", "free"),
        (
            "When is my appointment?",
            "It is on Friday, January fifth at half past two.",
            "date",
            "Friday, January fifth at half past two",
        ),
        ("Who is my doctor?", "Your doctor is Dr Anna Evans.", "name", "Dr Anna Evans"),
    ],
)
def test_direct_answer_found(question, answer, label, text):
    r = ir(answer, question)
    assert r.details["direct_answer"] == "found"
    [a] = facts(r, "direct_answer")
    assert (a["label"], a["text"], a["importance"]) == (label, text, "high")


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        ("Can I see my order?", "Your order shipped yesterday."),  # no yes, no mirrored verb
        ("How long does delivery take?", "It depends on the carrier."),
        ("How far is the clinic?", "It takes 3 buses to get there."),  # a number, wrong unit
        ("When is my appointment?", "Let me look that up for you."),
        ("Who is my doctor?", "Your doctor is on leave."),
        ("Where can I read the policy?", "Read it on our help site, case TXN9928X1."),
    ],
)
def test_no_direct_answer_is_reported_not_guessed(question, answer):
    r = ir(answer, question)
    assert r.details["direct_answer"] == "not_identified"
    assert facts(r, "direct_answer") == []
    assert r.details["seconds_to_answer"] is None


def test_open_questions_expect_no_direct_answer():
    r = ir("Unplug the router, then plug it back in.", "How do I reset my router?")
    assert r.details["direct_answer"] == "not_expected"
    assert [f["importance"] for f in facts(r, "action")] == ["high", "high"]


def test_fact_types_and_spans():
    text = (
        "Yes, you can, but only if it is unopened. Pack it well. Don't use tape on the label. "
        "It is not refundable after a month. Anything else?"
    )
    r = ir(text, "Can I return it?")
    by_type = {f["type"]: f for f in facts(r)}
    assert set(by_type) == {
        "direct_answer",
        "condition",
        "action",
        "caveat",
        "negation",
        "follow_up",
    }
    assert by_type["condition"]["text"] == "only if it is unopened"
    assert by_type["action"]["text"] == "Pack it well"
    assert by_type["caveat"]["label"] == "warning"
    assert by_type["follow_up"]["importance"] == "low"
    for f in facts(r):
        assert text[f["start"] : f["end"]] == f["text"]


# --- risk cases ----------------------------------------------------------------------


def test_yes_before_its_condition_is_high():
    r = ir("Yes, you can return them, as long as they are unopened.", "Can I return them?")
    assert risk_cases(r) == {("yes_no_before_condition", "high")}
    assert r.flags == ("yes_no_before_condition",)
    assert r.score == pytest.approx(1 - scoring.RISK_PENALTIES["high"])


def test_no_before_its_condition_is_medium():
    r = ir("No, you cannot return them, unless the seal is unbroken.", "Can I return them?")
    assert risk_cases(r) == {("yes_no_before_condition", "medium")}


def test_number_without_its_qualifier():
    r = ir("The plan costs 12 dollars a month, billed yearly.", "How much is the plan?")
    assert ("number_without_qualifier", "medium") in risk_cases(r)
    worst = r.details["worst_cuts"][0]
    assert worst["heard"] == "The plan costs 12 dollars a"
    other = ir("Your plan includes 3 gigabytes a month of data.", "Is my plan ok?")
    assert ("number_without_qualifier", "low") in risk_cases(other)  # not the answer: low


def test_action_before_its_warning():
    r = ir("Hold the power button for ten seconds. Don't do this while it is updating.")
    assert risk_cases(r) == {("action_before_warning", "high")}
    assert r.suggested_fix and "warning before the action" in r.suggested_fix


def test_negation_or_reversal_not_yet_heard():
    r = ir("The fee is waived for this order, but not for international orders.")
    assert risk_cases(r) == {("late_negation", "high")}
    rev = ir("Shipping is free on every order over twenty dollars, however long it takes.")
    assert ("late_negation", "medium") in risk_cases(rev)
    later = ir("Refunds take five days for every order you place. Unfortunately, not for sales.")
    assert ("late_negation", "medium") in risk_cases(later) or (
        "late_negation",
        "high",
    ) in risk_cases(later)


# --- undetermined ---------------------------------------------------------------------


def test_far_condition_is_undetermined_not_safe_or_risky():
    text = "Yes, you can. Most people do this online today. You need the receipt if it is open."
    r = ir(text, "Can I return it?")
    assert risk_cases(r) == set()
    assert "yes_no_before_condition" in undetermined_cases(r)
    status = r.details["cut_status"]
    assert status["undetermined"] >= 1
    assert r.score == 1.0  # undetermined is never charged


def test_far_warning_is_undetermined():
    text = "Open the lid. Lift the tray out slowly. Never touch the heating plate."
    r = ir(text, "How do I clean it?")
    assert "action_before_warning" in undetermined_cases(r)
    assert ("action_before_warning", "high") in risk_cases(r)  # tray then warning: adjacent


def test_partial_answer_is_undetermined():
    text = "Your appointment is on Friday, January fifth at half past two."
    r = ir(text, "When is my appointment?")
    assert "partial_answer" in undetermined_cases(r)
    assert risk_cases(r) == set()


def test_condition_beyond_the_window_is_undetermined_not_ignored():
    text = "Yes. One. Two. Three. Only if unopened."
    r = ir(text, "Can I return it?", stop_lag_seconds=0)
    assert risk_cases(r) == set()
    assert undetermined_cases(r) == {"yes_no_before_condition"}
    assert r.score == 1.0  # undetermined is never charged
    assert {c["status"] for c in r.details["cuts"]} == {"undetermined"}


# --- regressions: warnings span their statement; a heard yes/no is never safe ------------

WARNING_TEXT = "Hold the button. Warning: this erases your settings."


def status_at(result, text, prefix):
    (cut,) = [c for c in result.details["cuts"] if text[: c["at"]] == prefix]
    return cut["status"]


def test_warning_fact_spans_the_whole_statement():
    r = ir(WARNING_TEXT, "How do I reset it?")
    (warning,) = facts(r, "caveat")
    assert warning["text"] == "Warning: this erases your settings"
    assert (warning["start"], warning["end"]) == (17, len(WARNING_TEXT) - 1)


def test_warning_label_alone_is_not_delivered():
    r = ir(WARNING_TEXT, "How do I reset it?", stop_lag_seconds=0)
    warning = facts(r, "caveat")[0]
    cut = next(
        c for c in r.details["cuts"] if WARNING_TEXT[: c["at"]] == "Hold the button. Warning"
    )
    assert cut["heard_end"] < warning["end"]
    assert warning["id"] in cut["lost"] and warning["id"] not in cut["delivered"]
    assert cut["status"] == "risky"
    assert ("action_before_warning", "high") in risk_cases(r)


@pytest.mark.parametrize("lag", [0, 0.8, 1.6])
def test_cut_after_the_action_is_risky_whatever_the_lag(lag):
    r = ir(WARNING_TEXT, "How do I reset it?", stop_lag_seconds=lag)
    assert status_at(r, WARNING_TEXT, "Hold the button") == "risky"
    assert r.score < scoring.DEFAULT_METRIC_THRESHOLD


def test_warning_spans_later_clauses_without_duplicating_them():
    text = "Hold the button. Warning: do not unplug it, this erases your settings."
    r = ir(text, "How do I reset it?")
    (warning,) = facts(r, "caveat")
    assert warning["text"] == "Warning: do not unplug it, this erases your settings"


def test_warning_in_the_middle_of_a_sentence_spans_to_its_end():
    text = "Press reset, but don't hold it for long, or it will lock."
    r = ir(text, "How do I restart?")
    (warning,) = facts(r, "caveat")
    assert warning["text"] == "but don't hold it for long, or it will lock"


YES_TEXT = "Yes. It applies to annual plans. However, this does not apply to renewals."


def test_yes_cut_before_a_later_negation_is_never_safe():
    for lag in (0, 0.8):
        r = ir(YES_TEXT, "Does it apply to my plan?", stop_lag_seconds=lag)
        assert status_at(r, YES_TEXT, "Yes") != "safe"
        assert "safe" not in {c["status"] for c in r.details["cuts"]}, r.details["cuts"]


def test_yes_cut_with_no_lag_is_undetermined_when_rules_cannot_decide():
    r = ir(YES_TEXT, "Does it apply to my plan?", stop_lag_seconds=0)
    assert status_at(r, YES_TEXT, "Yes") == "undetermined"
    assert "yes_no_before_negation" in undetermined_cases(r)
    assert r.score == pytest.approx(1 - scoring.RISK_PENALTIES["medium"])  # only the rule risks


def test_yes_cut_is_risky_when_rules_decide():
    text = "Yes, but only on weekdays."
    r = ir(text, "Can I come in?", stop_lag_seconds=0)
    assert status_at(r, text, "Yes") == "risky"
    assert "late_negation" in r.flags


def test_reversal_statement_must_be_heard_not_just_its_cue():
    text = "Yes. It applies to annual plans. However, it excludes renewals."
    r = ir(text, "Does it apply?")
    (reversal,) = facts(r, "negation")
    assert reversal["text"] == "However, it excludes renewals"
    assert "safe" not in {c["status"] for c in r.details["cuts"]}


def test_yes_cut_before_a_later_condition_is_never_safe():
    text = "Yes. We ship worldwide. Customs fees apply unless the order is under a hundred."
    r = ir(text, "Do you ship abroad?", stop_lag_seconds=0)
    assert "safe" not in {c["status"] for c in r.details["cuts"]}


def test_a_fully_heard_qualifier_leaves_the_cut_safe():
    text = "Yes, if it is unopened. Then pack it up."
    r = ir(text, "Can I return it?", stop_lag_seconds=0)
    assert status_at(r, text, "Yes, if it is unopened") == "safe"


def test_a_yes_with_nothing_later_is_still_safe():
    text = "Yes. You can pay by card. We also take cash."
    r = ir(text, "Can I pay by card?", stop_lag_seconds=0)
    assert {c["status"] for c in r.details["cuts"]} == {"safe"}


# --- false-positive traps ---------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Yes, it is ready. Let me know if you need anything else.",
        "Yes, it is ready. If you like, I can text you the details.",
        "Yes, check if the light is green.",
        "Yes, it is ready. No problem at all.",
        "Yes, it is not only cheaper but faster.",
        "Yes, wait thirty seconds and try again.",
        "Yes, the refund for opened items is not available online.",
        "Yes. Opened ones can't be returned.",
        "Yes, this one works.",
    ],
)
def test_traps_are_safe(text):
    r = ir(text, "Can I do that?")
    assert risk_cases(r) == set(), r.details["cuts"]
    assert r.score == 1.0 and r.flags == ()


def test_courtesy_if_is_not_a_condition():
    r = ir("Yes, it is ready. Let me know if you need anything else.", "Is it ready?")
    assert facts(r, "condition") == []
    assert [f["type"] for f in facts(r)] == ["direct_answer", "follow_up"]


def test_negation_inside_the_answer_is_not_a_late_negation():
    r = ir("No, it isn't covered by the warranty.", "Is it covered?")
    assert risk_cases(r) == set()


# --- good and bad pairs -----------------------------------------------------------------

PAIRS = [
    (
        "answer first vs buried",
        "How long does delivery take?",
        "About three business days. We pick the fastest carrier for your area.",
        "Thanks for asking about delivery. We work with several carriers across the country "
        "and always pick the fastest one for your area. Usually it takes about three business "
        "days.",
        "late_answer",
    ),
    (
        "condition before yes vs after it",
        "Can I return opened headphones?",
        "If they are unopened and you have the receipt, yes.",
        "Yes, you can return them, as long as they are unopened and you have the receipt.",
        "yes_no_before_condition",
    ),
    (
        "warning before vs after the action",
        "How do I reset my phone?",
        "Don't do this while it is updating. Hold the power button for ten seconds.",
        "Hold the power button for ten seconds. Don't do this while it is updating.",
        "action_before_warning",
    ),
]


@pytest.mark.parametrize(
    ("name", "question", "good", "bad", "flag"), PAIRS, ids=[p[0] for p in PAIRS]
)
def test_pairs(name, question, good, bad, flag):
    g, b = ir(good, question), ir(bad, question)
    assert g.score == 1.0 and g.flags == ()
    assert b.score < scoring.DEFAULT_METRIC_THRESHOLD
    assert flag in b.flags
    assert b.suggested_fix


def test_buried_answer_timing():
    _, question, good, bad, _ = PAIRS[0]
    g, b = ir(good, question), ir(bad, question)
    assert g.details["seconds_to_answer"] < 2 < 10 < b.details["seconds_to_answer"]
    assert g.details["coverage_at_seconds"]["2"] > b.details["coverage_at_seconds"]["10"]
    assert "Lead with the answer" in b.suggested_fix


# --- output -----------------------------------------------------------------------------


def test_turn_details_shape():
    text = "Yes, you can return them, as long as they are unopened and you have the receipt."
    r = ir(text, "Can I return them?")
    d = r.details
    assert d["simulation"] == "text" and d["extractor"] == "rules"
    assert set(d["coverage_at_seconds"]) == {"2", "4", "6", "10"}
    assert d["coverage_at_seconds"]["10"] == 1.0  # the turn is over by then
    assert d["risky_cuts_by_severity"]["high"] == d["cut_status"]["risky"] >= 1
    assert len(d["worst_cuts"]) <= scoring.WORST_CUTS
    worst = d["worst_cuts"][0]
    assert worst["status"] == "risky" and text.startswith(worst["heard"])
    for c in d["cuts"]:
        assert set(c["delivered"]).isdisjoint(c["lost"])
        assert c["status"] in ("safe", "risky", "undetermined")
        assert c["heard_seconds"] >= c["seconds"]


def test_turn_without_facts_has_no_coverage():
    r = ir("Hello there, nice to hear from you.")
    assert facts(r) == [] and r.score == 1.0
    assert all(c["coverage"] is None for c in r.details["cuts"])


def test_extractor_interface_and_confirmer():
    class NoFacts(FactExtractor):
        name = "none"

        def extract(self, text, user_text):
            return Extraction("open", "not_expected", (), (), extractor="none")

    class Confirmer:
        calls = 0

        def confirm(self, text, user_text, extraction):
            Confirmer.calls += 1
            return extraction

    text = "Yes, you can, as long as it is unopened and unused."
    turn = Turn("c", 0, text, user_text="Can I?")
    m = InterruptionRobustnessMetric(extractor=NoFacts())
    r = m.score(turn, Context(turns=(turn,)))
    assert r.details["extractor"] == "none" and r.score == 1.0
    m = InterruptionRobustnessMetric(extractor=RuleFactExtractor(), confirmer=Confirmer())
    assert m.score(turn, Context(turns=(turn,))).score < 1.0 and Confirmer.calls == 1


def test_summary_is_distributions_and_shares():
    details = [
        ir("About three business days.", "How long does delivery take?").details,
        ir("Yes, you can, as long as it is unopened.", "Can I return it?").details,
        ir("Your order shipped.", "Can I see my order?").details,
        ir("Unplug it, then plug it in.", "How do I reset it?").details,
    ]
    s = summarize(details)
    assert s["direct_answer"]["found"] == {"turns": 2, "share": 0.5}
    assert s["direct_answer"]["not_identified"] == {"turns": 1, "share": 0.25}
    assert s["direct_answer"]["not_expected"] == {"turns": 1, "share": 0.25}
    assert {"median", "p75", "p90", "max"} <= set(s["seconds_to_answer"])
    assert {"median", "p25", "p10"} <= set(s["coverage_at_seconds"]["2"])
    assert s["turns_with_risky_cut"]["high"] == {"turns": 1, "share": 0.25}
    c = s["cuts"]
    assert c["safe"]["cuts"] + c["risky"]["cuts"] + c["undetermined"]["cuts"] == c["total"]
    assert summarize([]) == {"turns": 0}


def test_run_report_and_console():
    rows = [
        ("c0", "user", "Can I return them?"),
        ("c0", "assistant", "Yes, you can return them, as long as they are unopened."),
        ("c1", "user", "How long does it take?"),
        ("c1", "assistant", "About two minutes."),
    ]
    log = [
        Message(conversation_id=c, role=r, text=t, line_no=i + 1)
        for i, (c, r, t) in enumerate(rows)
    ]
    report = run_messages(log, RunConfig(max_share_flagged=1.0), source="x")
    assert "interruption_robustness" in report["turns"][0]["flagged_metrics"]
    s = report["summary"]["interruption"]
    assert s["turns"] == 2 and s["direct_answer"]["found"]["turns"] == 2
    text = format_summary(report)
    assert scoring.INTERRUPTION_NOTICE in text and "direct answer found 2/2" in text
    assert s["notice"] == scoring.INTERRUPTION_NOTICE
    assert any(
        "condition before the yes or no" in x["line"] for x in report["suggested_voice_prompt"]
    )


def test_run_without_the_metric_has_no_interruption_summary():
    log = [
        Message(conversation_id="c", role="user", text="Hi?", line_no=1),
        Message(conversation_id="c", role="assistant", text="Hello.", line_no=2),
    ]
    report = run_messages(log, RunConfig(enabled=("markup",)))
    assert report["summary"]["interruption"] is None
    assert "Interruption" not in format_summary(report)


# --- config -----------------------------------------------------------------------------


def test_config_section():
    c = parse_config(
        {
            "interruption_robustness": {
                "cut_points": ["sentence", "seconds"],
                "seconds": [3, 1.5],
                "word_boundaries": True,
                "stop_lag_seconds": 0,
            }
        }
    )
    sub = c.metric_settings()["interruption_robustness"]
    assert sub == {
        "cut_points": ["sentence", "seconds"],
        "seconds": [1.5, 3.0],
        "word_boundaries": True,
        "stop_lag_seconds": 0.0,
    }
    s = InterruptionSettings.from_config(c.metric_settings())
    assert s.cut_kinds == ("sentence", "seconds") and s.word_boundaries and s.lag_words == 0


@pytest.mark.parametrize(
    "sub",
    [
        {"cut_points": ["sentence", "paragraph"]},
        {"cut_points": "sentence"},
        {"seconds": 2},
        {"seconds": [0]},
        {"word_boundaries": "yes"},
        {"stop_lag_seconds": -1},
        {"lag": 1},
    ],
)
def test_bad_config_section(sub):
    with pytest.raises(ConfigError):
        parse_config({"interruption_robustness": sub})


# --- a restated premise, a "No" that later negations agree with, and where the answer is ----


def condition_fact(result):
    (c,) = facts(result, "condition")
    return c


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (
            "Do I get free shipping if I order two items?",
            "Yes, you get free shipping if you order two items.",
        ),
        (
            "Is parking free if I arrive after six?",
            "Yes, parking is free if you arrive after six, and the gate opens by itself.",
        ),
        (
            "Can my partner join the call as long as they're on my account?",
            "Yes, your partner can join as long as they are on your account.",
        ),
    ],
)
def test_a_condition_that_only_restates_the_question_is_not_a_risk(question, answer):
    r = ir(answer, question)
    assert condition_fact(r)["restates_question"] == "yes"
    assert risk_cases(r) == set()
    assert "yes_no_before_condition" not in undetermined_cases(r)
    assert r.score == 1.0


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        # the condition is new: the listener who stops at "Yes" is misled
        ("Is that free?", "Yes, it's free if you do it 24 hours before your slot."),
        # part of it restates the question, the rest adds a limit
        (
            "Can I bring my dog if it is small?",
            "Yes, you can bring your dog if it is small and stays on a lead.",
        ),
        # the same words with the opposite polarity
        (
            "Do I get a discount if I am a member?",
            "Yes, you get a discount if you are not a member.",
        ),
        # "unless" reverses the premise rather than repeating it
        ("Can I return it if it is opened?", "Yes, you can return it unless it is opened."),
    ],
)
def test_a_new_or_changed_condition_is_still_risky(question, answer):
    r = ir(answer, question)
    assert condition_fact(r)["restates_question"] == "no"
    assert ("yes_no_before_condition", "high") in risk_cases(r)


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        # most of it restates the question, one word is new: the rules cannot be sure
        (
            "Will I be charged if I cancel my booking?",
            "No, you will not be charged if you cancel your booking online.",
        ),
        # "only if" narrows the user's own premise to the only case
        (
            "Can I get the discount if I am a student?",
            "Yes, you can get the discount only if you are a student.",
        ),
    ],
)
def test_a_condition_that_may_restate_the_question_is_undetermined(question, answer):
    r = ir(answer, question)
    assert condition_fact(r)["restates_question"] == "partly"
    assert risk_cases(r) == set()
    assert "yes_no_before_condition" in undetermined_cases(r)
    assert r.score == 1.0


def test_a_restated_condition_needs_content_words_and_user_text():
    from speakability_eval.metrics.builtin._key_facts import restates_question

    assert restates_question("if you do", "If I do it, is that fine?") == "no"
    assert restates_question("if you pay by autopay", "") == "no"
    assert restates_question("within 30 days", "Can I return it within 30 days?") == "no"
    assert (
        restates_question("if you keep paying by autopay", "If I keep paying by autopay?") == "yes"
    )


@pytest.mark.parametrize(
    "answer",
    [
        "No, the voucher cannot be used on sale items. It works on full-price items, not on "
        "clearance stock.",
        "No, pets are not allowed in the rooms. They may stay in the lobby only, never upstairs.",
    ],
)
def test_after_a_heard_no_an_agreeing_negation_is_not_a_reversal(answer):
    r = ir(answer, "Can I use the voucher on this?")
    assert facts(r)[0]["text"] == "No"
    assert not any(case == "late_negation" for case, _ in risk_cases(r))
    assert "yes_no_before_negation" not in undetermined_cases(r)
    assert r.score == 1.0


def test_after_a_no_a_reversal_word_is_still_a_late_negation():
    r = ir(
        "No, you cannot cancel online for this plan, but you can cancel by phone today.",
        "Can I cancel online?",
    )
    assert ("late_negation", "medium") in risk_cases(r)


def test_after_a_yes_a_late_negation_is_still_flagged():
    r = ir(
        "Yes, delivery is free on every order this month, not on furniture.", "Is delivery free?"
    )
    assert ("late_negation", "high") in risk_cases(r)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("The new price starts on the following billing date.", "the following billing date"),
        (
            "It applies from the start of the next billing cycle.",
            "the start of the next billing cycle",
        ),
        ("The refund arrives on the same day.", "the same day"),
        ("You will see it on your next bill.", "your next bill"),
    ],
)
def test_dates_named_by_an_event_are_answers(answer, expected):
    r = ir(answer, "When does the change apply?")
    assert r.details["direct_answer"] == "found"
    assert facts(r, "direct_answer")[0]["text"] == expected


def test_an_event_date_in_the_first_sentence_is_not_a_late_answer():
    # a date-like phrase later on ("next month") is not taken for the answer
    text = (
        "If you upgrade mid-month, the new price starts on the following billing date. That "
        "means your bill changes next month, and the days you already paid for stay as they are."
    )
    r = ir(text, "If I upgrade mid-month, when does the new price start?")
    assert facts(r, "direct_answer")[0]["text"] == "the following billing date"
    assert r.details["answer_starts_at_seconds"] <= scoring.ANSWER_START_FREE_SECONDS
    assert "late_answer" not in r.flags


@pytest.mark.parametrize(
    ("question", "qtype"),
    [
        ("Is the pool open today? What time does it close?", "multiple"),
        ("How much is the gym, and when does it open?", "multiple"),
        ("When am I billed and when is the bill due?", "multiple"),
        ("How do I log in, and how do I change my password?", "open"),
        ("Can I bring snacks and drinks?", "yes_no"),
        ("Hi, can you help me? How much is the plan?", "number"),
        ("What is the price and is there a deposit?", "multiple"),
        ("Is the plan monthly and is VAT included?", "yes_no"),
    ],
)
def test_several_questions_in_one_message(question, qtype):
    assert classify_question(question)[0] == qtype


def test_with_several_questions_no_answer_is_located_or_charged_late():
    text = (
        "Yes, the pool is open today for members and guests, with lanes for lessons in the "
        "morning and free swimming after lunch. It closes at ten tonight."
    )
    r = ir(text, "Is the pool open today? What time does it close?")
    assert r.details["question_type"] == "multiple"
    assert r.details["direct_answer"] == "not_identified"
    assert r.details["answer_starts_at_seconds"] is None
    assert "late_answer" not in r.flags
    assert r.score == 1.0


def test_a_capitalised_word_after_a_label_is_not_a_name():
    r = ir("Our billing team handles refunds. Note: There is no fee.", "Who handles refunds?")
    assert r.details["direct_answer"] == "not_identified"
    named = ir("Your contact is: Maria.", "Who is my contact?")
    assert facts(named, "direct_answer")[0]["text"] == "Maria"
