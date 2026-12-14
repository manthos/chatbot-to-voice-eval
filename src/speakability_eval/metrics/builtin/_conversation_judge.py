"""Conversation judges: `conciseness_judge` and `speakability_judge`.

Both use the vendored prompts unchanged (`templates.render_*`), run only with
`speakeval run --judge`, and go through the one LLM client (its cache, call cap, retries and
failure counts). The prompts rate a whole conversation, so a call carries one conversation
(only the judged turns of it when a sample was drawn), split into several calls when it does
not fit the model's context window. Each reply is an array with one entry per `turn_id`; an
entry is matched to its turn by that id. A turn with a missing, duplicated, malformed or null
entry stays unscored and is counted by reason, as does every turn of a failed call or of a
call whose prompt the server reports as cut by the context window.

Scores come from `scoring`: speakability 0/1 -> 0.0/1.0; conciseness 1/2/3 -> 0.0/0.5/1.0.
"""

from __future__ import annotations

import hashlib
from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from ... import scoring, templates
from ...llm import LLMClient, LLMError, LLMTruncatedError, check_prompt_tokens
from ...turns import ConversationTurns
from ..base import Context, Metric, MetricResult, Turn

NOTICE = (
    "Judge ratings come from a language model reading prompts written for voice agents. "
    "They are diagnostic and not validated against human listeners."
)
UNSCORED_REASONS = (
    "not_sampled",
    "too_long",
    "call_failed",
    "prompt_truncated",
    "missing",
    "invalid",
    "null_rating",
)
TurnKey = tuple[str, int]  # (conversation_id, turn_id)


@dataclass(frozen=True)
class Rating:
    rating: int
    explanation: str
    failure_modes: tuple[str, ...] = ()


class _NullRating(Exception):
    """The entry is valid but carries no rating (null)."""


def sample_turns(
    conversations: Sequence[ConversationTurns], max_turns: int | None, seed: int
) -> set[TurnKey] | None:
    """The turns to judge, or None for all of them.

    With a limit, turns are ranked by a hash of the seed and the turn's own identity and the
    first `max_turns` are kept: the same log, limit and seed always give the same turns,
    whatever the Python version, and a turn's rank does not change when others are added."""
    population = [
        (c.conversation_id, t.turn_id) for c in conversations for t in c.turns if t.text.strip()
    ]
    if max_turns is None or max_turns >= len(population):
        return None

    def rank(key: TurnKey) -> str:
        return hashlib.sha256(f"{seed}\0{key[0]}\0{key[1]}".encode()).hexdigest()

    return set(sorted(population, key=rank)[:max_turns])


def _whole_number(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("not a number")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    raise ValueError("not a whole number")


def reply_entries(payload: Any) -> list[dict[str, Any]]:
    """The entries of a decoded reply: an array of objects, or an object holding that array."""
    if isinstance(payload, dict):
        lists = [v for v in payload.values() if isinstance(v, list)]
        payload = lists[0] if len(lists) == 1 else [payload]
    if not isinstance(payload, list) or not all(isinstance(e, dict) for e in payload):
        raise ValueError("expected an array of objects")
    return payload


class ConversationJudgeMetric(Metric):
    """Base for the judges that rate whole conversations. Unbound (as the registry holds it)
    it applies to nothing; `bind` returns a copy that has a client."""

    kind = "judge"
    version = "0.1.0"
    template: ClassVar[str]  # "conciseness" or "speakability"
    rating_scores: ClassVar[dict[int, float]]
    fixes: ClassVar[dict[str, str]] = {}

    def __init__(
        self,
        client: LLMClient | None = None,
        *,
        context_tokens: int = scoring.DEFAULT_LLM_CONTEXT_TOKENS,
        selected: set[TurnKey] | None = None,
    ) -> None:
        self.client = client
        self.context_tokens = context_tokens
        self.selected = selected  # None: every turn with text
        self._ratings: dict[TurnKey, Rating] = {}
        self._unscored: dict[TurnKey, str] = {}
        self.eligible = 0
        self.batches = 0
        self.failed_batches = 0
        self.unexpected_entries = 0
        self.truncated_batches = 0
        self.call_failures: dict[str, int] = {}

    def bind(
        self,
        client: LLMClient,
        *,
        context_tokens: int,
        selected: set[TurnKey] | None,
    ) -> ConversationJudgeMetric:
        """A copy that asks `client`; the registry's instance is left untouched."""
        return type(self)(client, context_tokens=context_tokens, selected=selected)

    # -- what a subclass says ---------------------------------------------------------------

    @abstractmethod
    def render(self, turns: list[templates.TextTurn]) -> str: ...

    @abstractmethod
    def read_entry(self, entry: dict[str, Any]) -> Rating:
        """Validate one reply entry; ValueError when malformed, _NullRating for a null."""

    @abstractmethod
    def flags_for(self, rating: Rating) -> tuple[str, ...]: ...

    # -- the calls --------------------------------------------------------------------------

    def prepare(self, conversations: Sequence[ConversationTurns]) -> None:
        """Rate every selected turn: one call per conversation, or per piece of one."""
        if self.client is None:
            return
        for conv in conversations:
            with_text = [t for t in conv.turns if t.text.strip()]
            self.eligible += len(with_text)
            chosen: list[Turn] = []
            for t in with_text:
                if self.selected is None or (conv.conversation_id, t.turn_id) in self.selected:
                    chosen.append(t)
                else:
                    self._unscored[(conv.conversation_id, t.turn_id)] = "not_sampled"
            for batch in self._batches(chosen, conv.conversation_id):
                self._ask(conv.conversation_id, batch)

    def _fits(self, chars: int, turns: int) -> bool:
        reply = (
            scoring.JUDGE_REPLY_TOKENS_BASE + scoring.JUDGE_REPLY_TOKENS_PER_TURN[self.id] * turns
        )
        prompt = chars / scoring.BUDGET_CHARS_PER_TOKEN
        return prompt + reply <= scoring.TRUNCATION_FILL_RATIO * self.context_tokens

    def _batches(self, turns: Sequence[Turn], conversation_id: str) -> list[list[Turn]]:
        """Consecutive turns, as many per call as the context window holds."""
        fixed = len(self.render([]))
        batches: list[list[Turn]] = []
        current: list[Turn] = []
        size = fixed
        for t in turns:
            own = len(self.render([templates.text_turn(t)])) - fixed + 2
            if not self._fits(fixed + own, 1):
                self._unscored[(conversation_id, t.turn_id)] = "too_long"
                continue
            if current and not self._fits(size + own, len(current) + 1):
                batches.append(current)
                current, size = [], fixed
            current.append(t)
            size += own
        if current:
            batches.append(current)
        return batches

    def _ask(self, conversation_id: str, batch: list[Turn]) -> None:
        assert self.client is not None
        prompt = self.render([templates.text_turn(t) for t in batch])
        chars, ctx = len(prompt), self.context_tokens

        def check(tokens: int) -> None:
            check_prompt_tokens(tokens, chars, ctx)

        self.batches += 1
        try:
            entries = self.client.complete(
                [{"role": "user", "content": prompt}],
                reply_entries,
                kind=list,
                check_tokens=check,
            ).value
        except LLMError as exc:
            self.failed_batches += 1
            reason = "prompt_truncated" if isinstance(exc, LLMTruncatedError) else "call_failed"
            self.truncated_batches += reason == "prompt_truncated"
            self.call_failures[exc.reason] = self.call_failures.get(exc.reason, 0) + 1
            for t in batch:
                self._unscored[(conversation_id, t.turn_id)] = reason
            return
        wanted = {t.turn_id for t in batch}
        by_id: dict[int, list[dict[str, Any]]] = {}
        for entry in entries:
            try:
                tid = _whole_number(entry.get("turn_id"))
            except ValueError:
                tid = None
            if tid in wanted and tid is not None:
                by_id.setdefault(tid, []).append(entry)
            else:
                self.unexpected_entries += 1
        for t in batch:
            key = (conversation_id, t.turn_id)
            found = by_id.get(t.turn_id, [])
            if not found:
                self._unscored[key] = "missing"
            elif len(found) > 1:
                self._unscored[key] = "invalid"  # two answers for one turn: trust neither
            else:
                try:
                    self._ratings[key] = self.read_entry(found[0])
                except _NullRating:
                    self._unscored[key] = "null_rating"
                except ValueError:
                    self._unscored[key] = "invalid"

    # -- Metric interface -------------------------------------------------------------------

    def applies_to(self, turn: Turn, context: Context) -> bool:
        return (turn.conversation_id, turn.turn_id) in self._ratings

    def unscored_reason(self, turn: Turn) -> str | None:
        """Why a turn with text has no score from this judge (None: it has one)."""
        key = (turn.conversation_id, turn.turn_id)
        if key in self._ratings or not turn.text.strip():
            return None
        return self._unscored.get(key)

    def score(self, turn: Turn, context: Context) -> MetricResult:
        rating = self._ratings[(turn.conversation_id, turn.turn_id)]
        lines = [self.fixes[m] for m in self._fix_keys(rating) if m in self.fixes]
        return MetricResult(
            score=self.rating_scores[rating.rating],
            flags=self.flags_for(rating),
            suggested_fix="\n".join(dict.fromkeys(lines)) or None,
            details={
                "rating": rating.rating,
                "explanation": rating.explanation,
                "failure_modes": list(rating.failure_modes),
            },
        )

    def _fix_keys(self, rating: Rating) -> tuple[str, ...]:
        return rating.failure_modes

    def report(self) -> dict[str, Any]:
        sampled = self.eligible - sum(r == "not_sampled" for r in self._unscored.values())
        unscored = {r: 0 for r in UNSCORED_REASONS}
        for reason in self._unscored.values():
            unscored[reason] += 1
        return {
            "eligible_turns": self.eligible,
            "judged_turns": sampled,  # turns the judge was asked about
            "scored_turns": len(self._ratings),
            "unscored_turns": unscored,
            "calls": self.batches,
            "failed_calls": self.failed_batches,
            "failure_reasons": dict(self.call_failures),
            "truncated_calls": self.truncated_batches,
            "unexpected_entries": self.unexpected_entries,
        }


def _rating_of(entry: dict[str, Any], allowed: Sequence[int]) -> int:
    value = entry.get("rating")
    if value is None:
        raise _NullRating
    rating = _whole_number(value)
    if rating not in allowed:
        raise ValueError(f"rating {rating} is not one of {list(allowed)}")
    return rating


def _explanation(entry: dict[str, Any]) -> str:
    text = entry.get("explanation")
    text = " ".join(text.split()) if isinstance(text, str) else ""
    if len(text) > scoring.JUDGE_EXPLANATION_CHARS:
        text = text[: scoring.JUDGE_EXPLANATION_CHARS - 3] + "..."
    return text


class ConcisenessJudgeMetric(ConversationJudgeMetric):
    id = scoring.CONCISENESS_JUDGE
    description = (
        "A model rates how concise and easy to take in each answer is when heard "
        "(vendored prompt; 1 not concise, 2 adequate, 3 concise)."
    )
    template = "conciseness"
    rating_scores = scoring.CONCISENESS_RATING_SCORES
    fixes = {
        "verbosity_or_filler": "Cut filler and repetition; say each thing once.",
        "excess_information_density": (
            "Give only a few facts at a time, then let the listener ask for more."
        ),
        "over_enumeration_or_list_exhaustion": (
            "Summarise long lists in a sentence and offer the details on request."
        ),
        "contextually_disproportionate_detail": (
            "Give only the background the question needs; offer more if asked."
        ),
    }

    def render(self, turns: list[templates.TextTurn]) -> str:
        return templates.render_conciseness(turns)

    def read_entry(self, entry: dict[str, Any]) -> Rating:
        rating = _rating_of(entry, tuple(self.rating_scores))
        modes = entry.get("failure_modes")
        known = tuple(
            dict.fromkeys(
                m.strip().lower()
                for m in (modes if isinstance(modes, list) else [])
                if isinstance(m, str) and m.strip().lower() in templates.CONCISENESS_FAILURE_MODES
            )
        )
        return Rating(rating, _explanation(entry), known)

    def flags_for(self, rating: Rating) -> tuple[str, ...]:
        return rating.failure_modes


GENERAL_FORMAT_LINE = "Write plain spoken sentences only: no markdown, symbols, JSON or emoji."
GLOSS_LINE = "Never give a term and its translation or synonym together."


class SpeakabilityJudgeMetric(ConversationJudgeMetric):
    id = scoring.SPEAKABILITY_JUDGE
    description = (
        "A model checks each answer for text a voice cannot say: markdown, JSON, emoji, "
        "missing spaces, glossed terms (vendored prompt; 0 violation, 1 voice-friendly)."
    )
    template = "speakability"
    rating_scores = scoring.SPEAKABILITY_RATING_SCORES
    fixes = {
        # two lines: the general one is dropped from the addendum when the markdown line of the
        # markup metric is there (`addendum.COVERED_BY`); the second is not covered by any rule
        "violation": f"{GENERAL_FORMAT_LINE}\n{GLOSS_LINE}"
    }

    def render(self, turns: list[templates.TextTurn]) -> str:
        return templates.render_speakability(turns)

    def read_entry(self, entry: dict[str, Any]) -> Rating:
        return Rating(_rating_of(entry, tuple(self.rating_scores)), _explanation(entry))

    def flags_for(self, rating: Rating) -> tuple[str, ...]:
        return ("violation",) if rating.rating == 0 else ()

    def _fix_keys(self, rating: Rating) -> tuple[str, ...]:
        return ("violation",) if rating.rating == 0 else ()
