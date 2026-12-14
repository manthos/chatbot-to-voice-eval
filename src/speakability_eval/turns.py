"""Build spoken turns from a validated log.

Consecutive assistant messages are merged into one turn (a voice agent says them back
to back), joined by a blank line, and each message's offsets are kept. A turn's
context is the user message(s) right before it. A new turn starts at a user message
that follows an assistant message, as in the log schema.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .metrics.base import Context, Turn
from .schema import Message, group_conversations

JOINER = "\n\n"


@dataclass(frozen=True)
class ConversationTurns:
    conversation_id: str
    turns: tuple[Turn, ...]
    context: Context


def _merge(
    conversation_id: str, turn_id: int, user_parts: list[str], assistant: list[Message]
) -> Turn:
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    lines: list[int] = []
    pos = 0
    for m in assistant:
        if not m.text.strip():
            continue
        if parts:
            pos += len(JOINER)
        parts.append(m.text)
        spans.append((pos, pos + len(m.text)))
        lines.append(m.line_no)
        pos += len(m.text)
    language = next((m.language for m in assistant if m.language), None)
    return Turn(
        conversation_id=conversation_id,
        turn_id=turn_id,
        text=JOINER.join(parts),
        language=language,
        elements=tuple(el for m in assistant for el in m.elements),
        role="assistant",
        user_text="\n".join(u for u in user_parts if u.strip()),
        message_spans=tuple(spans),
        line_numbers=tuple(lines),
    )


def build_conversation(conversation_id: str, messages: Iterable[Message]) -> ConversationTurns:
    turns: list[Turn] = []
    user_parts: list[str] = []
    assistant: list[Message] = []
    for m in messages:
        if m.role == "user":
            if assistant:
                turns.append(_merge(conversation_id, len(turns), user_parts, assistant))
                user_parts, assistant = [], []
            user_parts.append(m.text)
        else:
            assistant.append(m)
    if assistant:
        turns.append(_merge(conversation_id, len(turns), user_parts, assistant))
    context = Context(turns=tuple(turns), user_texts=tuple(t.user_text for t in turns))
    return ConversationTurns(conversation_id, tuple(turns), context)


def build_turns(messages: Iterable[Message]) -> list[ConversationTurns]:
    return [build_conversation(cid, msgs) for cid, msgs in group_conversations(messages).items()]
