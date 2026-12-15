"""Scoring constants for the rule metrics and for run aggregation.

Every number in this file was chosen by inspection of a few dozen synthetic answers,
asking "how bad does this sound when read aloud by a text-to-speech voice?". None of
them was fitted to, or validated against, human listeners. Change them here, not in the
metric modules.

A rule metric starts at 1.0 and subtracts one penalty per finding. Only the first
MAX_COUNTED_PER_KEY findings of each kind are charged, so a long answer with many emoji
is not driven to zero by repetition alone. The score never drops below 0.
"""

from __future__ import annotations

from collections.abc import Iterable

MAX_COUNTED_PER_KEY = 3

# Codes, URLs and emails that the user asked for, or that the answer says to note down,
# are charged at this fraction of the normal penalty and flagged as lenient.
LENIENT_FACTOR = 0.3

MARKUP_PENALTIES = {
    "code_fence": 0.5,
    "json": 0.4,
    "html": 0.25,
    "html_entity": 0.1,
    "heading": 0.2,
    "md_link": 0.2,
    "emphasis": 0.15,
    "inline_code": 0.15,
    "blockquote": 0.1,
    "hr": 0.1,
    "emoji": 0.15,
    "symbol": 0.1,
}

URL_PENALTY = 0.35
URL_LONG_CHARS = 40
URL_LONG_EXTRA = 0.15
EMAIL_PENALTY = 0.25
CODE_PENALTY = 0.3
CODE_LONG_CHARS = 16
CODE_LONG_EXTRA = 0.1
CODE_MIN_CHARS = 8  # shorter tokens are never treated as identifiers
CODE_MIN_DIGITS = 4  # letter+digit tokens need at least this many digits
CODE_MIN_DIGIT_RUN = 9  # a bare run of digits this long counts as an identifier

TABLE_PENALTY = 0.5
LIST_BASE_PENALTY = 0.2
LIST_PER_ITEM_PENALTY = 0.05
LIST_MAX_PENALTY = 0.5
LIST_MIN_ITEMS = 2
ENUM_PENALTY = 0.2
ENUM_MIN_ITEMS = 6  # five items read fine aloud; six or more of short items do not
ENUM_MAX_MEDIAN_WORDS = 3  # longer items are clauses, not a list
INLINE_NUMBERING_PENALTY = 0.2
INLINE_NUMBERING_MIN = 3  # "(1) ... (2) ... (3) ..."

VISUAL_REFERENCE_PENALTY = 0.3

RICH_ELEMENT_PENALTY = 0.3
RICH_TEXT_PENALTIES = {
    "text_image": 0.3,
    "text_link": 0.2,
    "html_ui": 0.3,
    "bracket_buttons": 0.2,
    "citation_marker": 0.1,
}

# numbers_dates_units: one oddity at 0.25 sits exactly on the default metric threshold and
# is tolerated; a date, or any two oddities, are flagged.
NUMBERS_PENALTIES = {
    "iso_date": 0.3,
    "slash_date": 0.3,
    "time_24h": 0.25,
    "version": 0.25,
    "currency_shorthand": 0.25,
    "long_number": 0.25,
    "numeric_range": 0.2,
    "unit_abbrev": 0.15,
}
LONG_NUMBER_MIN_DIGITS = 6  # unformatted digit runs this long; 9+ are identifiers (see CODE_*)

# spoken_duration.
DEFAULT_WORDS_PER_MINUTE = 150.0
DEFAULT_MAX_TURN_SECONDS = 20.0  # no charge up to this long
DURATION_PENALTY_PER_SECOND = 0.02  # charged for each second beyond the free allowance
DURATION_MAX_PENALTY = 0.6
DEFAULT_MAX_SENTENCE_WORDS = 30  # spoken words
LONG_SENTENCE_PENALTY = 0.15
VERY_LONG_SENTENCE_EXTRA_WORDS = 20  # beyond the maximum: charged at the higher rate
VERY_LONG_SENTENCE_PENALTY = 0.3
# Words a voice would use for a symbol; anything not listed is not counted.
SYMBOL_SPOKEN_WORDS = {
    "%": 1,
    "$": 1,
    "\u20ac": 1,
    "\u00a3": 1,
    "\u00a5": 1,
    "&": 1,
    "+": 1,
    "=": 1,
    "/": 1,
    "@": 1,
    "#": 1,
    "\u00b0": 1,
    "<": 1,
    ">": 1,
    "~": 1,
    "^": 1,
    "\\": 1,
}
MAX_SPOKEN_NUMBER_DIGITS = 12  # longer digit strings are counted one word per digit

# interruption_robustness: a text simulation of a listener cutting the voice off. All values
# below were chosen by inspection of synthetic answers, like everything else in this file;
# none was measured on real barge-in, real listeners or speech recognition.
CUT_KINDS = ("sentence", "clause", "list_item", "first_number", "conclusion", "seconds")
DEFAULT_CUT_KINDS = CUT_KINDS
DEFAULT_CUT_SECONDS = (2.0, 4.0, 6.0, 10.0)
DEFAULT_WORD_BOUNDARY_CUTS = False  # a cut after every word: thorough but noisy
# Words still spoken after the listener starts talking, before the voice stops. At 150 words
# per minute 0.8 seconds is two words.
DEFAULT_STOP_LAG_SECONDS = 0.8
# Key-fact importance, used to weight coverage (share of key facts fully heard).
FACT_IMPORTANCE_WEIGHTS = {"high": 3.0, "medium": 2.0, "low": 1.0}
# A condition or warning in the same sentence as the answer or action, or at the start of
# the next one, belongs to it (a risk when missed); one this many sentences later may or may
# not (the cut is undetermined). For a heard yes or no, a condition, negation or reversal
# anywhere later is never ignored: when the rules cannot tie it to the answer, the cut is
# undetermined too. Warnings further away than this are still treated as unrelated.
ASSOCIATION_UNDETERMINED_SENTENCES = 2
# Each distinct risk (case and fact) is charged once, at its highest severity.
RISK_PENALTIES = {"high": 0.3, "medium": 0.15, "low": 0.05}
SEVERITY_RANK = {"high": 3, "medium": 2, "low": 1}
# The direct answer should start within this many seconds (about seven words); every second
# later costs LATE_ANSWER_PENALTY_PER_SECOND. Time until it is fully heard is reported only.
ANSWER_START_FREE_SECONDS = 3.0
LATE_ANSWER_PENALTY_PER_SECOND = 0.05
LATE_ANSWER_MAX_PENALTY = 0.4
WORST_CUTS = 3

# Wrong-takeaway judge (`run --judge`) and the LLM client behind it. The judge looks only at
# cuts the rules left undetermined; its severity is charged like any other risk.
JUDGE_CASE = "wrong_takeaway"
DEFAULT_LLM_BASE_URL = "http://localhost:11434/v1"  # a local Ollama server
# `qwen3:4b` always thinks, which wastes tokens and, with a small output limit, can leave an
# empty reply; the instruct variant does not think.
DEFAULT_LLM_MODEL = "qwen3:4b-instruct"
DEFAULT_LLM_REASONING_EFFORT = "none"
LLM_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high")  # "" sends none at all
LLM_TEMPERATURE = 0
# Seconds to wait for one reply when `llm.timeout_seconds` is not set. A local model may need to
# load first and, on a CPU, read a long prompt slowly, so it gets longer than a hosted one.
DEFAULT_LLM_TIMEOUT_LOCAL_SECONDS = 300.0
DEFAULT_LLM_TIMEOUT_REMOTE_SECONDS = 120.0
DEFAULT_LLM_RETRIES = 2  # extra attempts after the first, for network errors, 429 and 5xx
DEFAULT_LLM_MAX_CALLS = 200  # requests sent per run, retries included; cache hits are free
DEFAULT_LLM_CACHE_DIR = ".speakeval-cache"  # git-ignored; "" turns the cache off
# The model's context window as configured on the server. Ollama's default is 4096 tokens
# (raise it with `PARAMETER num_ctx` in a Modelfile and set `llm.context_tokens` to match).
DEFAULT_LLM_CONTEXT_TOKENS = 4096
# Truncation check, from the prompt token count the server reports: a prompt using this share
# of the window was cut or leaves no room for the reply; a count below this share of the
# estimate means the server saw less text than was sent (estimate only above the minimum).
TRUNCATION_FILL_RATIO = 0.95
TRUNCATION_SHORT_RATIO = 0.6
TRUNCATION_MIN_ESTIMATE_TOKENS = 256
CHARS_PER_TOKEN = 4.0  # typical for English prose; used only to estimate a prompt's tokens
# Batch sizing is deliberately pessimistic (more tokens per character than real text has) so
# that a batch estimated to fit does fit.
BUDGET_CHARS_PER_TOKEN = 3.5
LLM_RETRY_BACKOFF_SECONDS = 0.5  # doubled after each failed attempt
LLM_MAX_CONSECUTIVE_FAILURES = 3  # then the endpoint counts as down for the rest of the run
JUDGE_REASON_CHARS = 240
# Redaction before text goes to a non-local endpoint.
REDACT_ID_MIN_CHARS = 12  # a token with a digit this long is an identifier
REDACT_DIGITS_MIN = 9  # a bare digit run this long is an identifier
REDACT_PHONE_MIN_DIGITS = 7
REDACT_PHONE_MAX_DIGITS = 15
# `import --redact` also replaces card-like numbers: this many digits, in one run or in groups
# split by single spaces or hyphens. No checksum is tried, so some other long numbers go too.
REDACT_CARD_MIN_DIGITS = 13
REDACT_CARD_MAX_DIGITS = 19

# `import`: converting a log from another format. Conversations are sampled by a hash of the
# seed and the conversation's position, so the same input, count and seed give the same ones.
IMPORT_DEFAULT_SEED = 0
IMPORT_ID_PREFIX = "conv-"  # generated conversation ids: conv-0001, numbered by input position
IMPORT_ID_MIN_DIGITS = 4

# Conversation judges (`run --judge`): conciseness_judge and speakability_judge use the vendored
# prompts unchanged, one conversation per call, split when it does not fit the context window.
CONCISENESS_JUDGE = "conciseness_judge"
SPEAKABILITY_JUDGE = "speakability_judge"
# Speakability rating 0 (any violation) or 1. Conciseness rating 1, 2, 3 (null: no assistant
# content, left unscored). The maps are the whole conversion to a 0..1 score.
SPEAKABILITY_RATING_SCORES = {0: 0.0, 1: 1.0}
CONCISENESS_RATING_SCORES = {1: 0.0, 2: 0.5, 3: 1.0}
# Conciseness is flagged below 0.5, so only rating 1 flags; rating 2 is "adequate".
CONCISENESS_JUDGE_THRESHOLD = 0.5
METRIC_THRESHOLDS = {CONCISENESS_JUDGE: CONCISENESS_JUDGE_THRESHOLD}
JUDGE_EXPLANATION_CHARS = 600
# Room kept for the reply when sizing a call: tokens per turn rated, plus a fixed part.
JUDGE_REPLY_TOKENS_PER_TURN = {CONCISENESS_JUDGE: 160, SPEAKABILITY_JUDGE: 100}
JUDGE_REPLY_TOKENS_BASE = 60
# Sampling: at most this many turns are judged (None: all); the seed makes the choice repeat.
DEFAULT_JUDGE_MAX_TURNS: int | None = None
DEFAULT_JUDGE_SEED = 20260101

# Run level.
DEFAULT_WEIGHT = 1.0
# A turn is flagged when any metric scores below its threshold; one URL, list, table or
# code fence is enough.
DEFAULT_METRIC_THRESHOLD = 0.75
DEFAULT_MAX_SHARE_FLAGGED = 0.25  # the run fails when more turns than this are flagged
# Which flagged share decides the exit code: the one without judges is deterministic and
# comparable across runs; judges can be made to decide in the config.
DEFAULT_JUDGES_DECIDE_EXIT = False
DEFAULT_WORST_TURNS = 5
LOWER_PERCENTILES = (10, 25)
DURATION_PERCENTILES = (75, 90)

# Voice-prompt lines (`--addendum`, the report): two lines are near-duplicates when their word
# sets have a Jaccard similarity of at least ADDENDUM_JACCARD, or one covers at least
# ADDENDUM_OVERLAP of the shorter line while still sharing ADDENDUM_OVERLAP_JACCARD overall.
ADDENDUM_JACCARD = 0.8
ADDENDUM_OVERLAP = 0.9
ADDENDUM_OVERLAP_JACCARD = 0.5

DISCLAIMER = "Scores are diagnostic and not validated against human listeners."
INTERRUPTION_NOTICE = (
    "Text simulation: it does not measure real barge-in, whether people interrupt, or "
    "speech-recognition errors."
)


def penalty_score(penalties: Iterable[float]) -> float:
    """1 minus the summed penalties, clamped to 0..1 and rounded."""
    return round(min(1.0, max(0.0, 1.0 - sum(penalties))), 4)
