"""Render the vendored judge prompts on plain text turns, offline.

Expected judge output shapes (JSON array, one entry per turn_id):

conciseness:  [{"turn_id": int, "explanation": str,
                "failure_modes": [str, ...], "rating": 1 | 2 | 3 | null}]
              failure_modes values: verbosity_or_filler, excess_information_density,
              over_enumeration_or_list_exhaustion, contextually_disproportionate_detail.
              Rating 3 or null requires an empty failure_modes list.
speakability: [{"turn_id": int, "explanation": str, "rating": 0 | 1}]
              0 means at least one violation was found, 1 means voice-friendly.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from importlib import resources

import yaml

from .metrics.base import Turn
from .schema import Message

NO_INTERRUPTIONS = "No interruptions in this data."
EMPTY_LANGUAGE_GUIDANCE = ""

CONCISENESS_FIELDS = frozenset(
    {"conversation_turns", "interruption_tags_reference", "language_guidance"}
)
SPEAKABILITY_FIELDS = frozenset({"assistant_turns_formatted", "language_guidance"})

CONCISENESS_FAILURE_MODES = (
    "verbosity_or_filler",
    "excess_information_density",
    "over_enumeration_or_list_exhaustion",
    "contextually_disproportionate_detail",
)


@dataclass(frozen=True)
class TextTurn:
    turn_id: int
    entries: tuple[tuple[str, str], ...]  # (role, text) in order

    def assistant_text(self) -> str:
        return "\n".join(t for r, t in self.entries if r == "assistant")


@cache
def _prompts() -> dict:
    text = (
        resources.files("speakability_eval.vendor")
        .joinpath("judge_prompts.yaml")
        .read_text(encoding="utf-8")
    )
    return yaml.safe_load(text)["judge"]


def load_template(name: str) -> str:
    return _prompts()[name]["user_prompt"]


def group_turns(messages: list[Message]) -> list[TextTurn]:
    """A new turn starts at each user message that follows an assistant message."""
    turns: list[list[tuple[str, str]]] = []
    prev_role = None
    for m in messages:
        if not turns or (m.role == "user" and prev_role == "assistant"):
            turns.append([])
        turns[-1].append((m.role, m.text))
        prev_role = m.role
    return [TextTurn(i, tuple(e)) for i, e in enumerate(turns)]


def text_turn(turn: Turn) -> TextTurn:
    """A scored turn as the prompts show it: the user's words, then the assistant's. The
    turn id is the report's own, so a judge's answer matches back by id."""
    entries: list[tuple[str, str]] = []
    if turn.user_text.strip():
        entries.append(("user", turn.user_text))
    entries.append(("assistant", turn.text))
    return TextTurn(turn.turn_id, tuple(entries))


def format_conversation_turns(turns: list[TextTurn]) -> str:
    blocks = []
    for t in turns:
        lines = [f"Turn {t.turn_id}:"] + [f"- {role}: {text}" for role, text in t.entries]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def format_assistant_turns(turns: list[TextTurn]) -> str:
    return "\n\n".join(
        f"Turn {t.turn_id}: {t.assistant_text()}" for t in turns if t.assistant_text()
    )


def render_conciseness(turns: list[TextTurn]) -> str:
    return load_template("conciseness").format(
        conversation_turns=format_conversation_turns(turns),
        interruption_tags_reference=NO_INTERRUPTIONS,
        language_guidance=EMPTY_LANGUAGE_GUIDANCE,
    )


def render_speakability(turns: list[TextTurn]) -> str:
    return load_template("speakability").format(
        assistant_turns_formatted=format_assistant_turns(turns),
        language_guidance=EMPTY_LANGUAGE_GUIDANCE,
    )
