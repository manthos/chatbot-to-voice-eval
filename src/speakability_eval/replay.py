"""Export the user side of a log, to replay it against a changed agent with your own script.

One JSON object per conversation, in log order:

    {"conversation_id": "demo-1", "user_messages": ["How do I reset my router?", "How long?"]}

`user_messages` has one entry per answered turn, in order: the user message(s) that came right
before each assistant turn (consecutive user messages joined by a newline, exactly the text
`speakeval compare` checks when it pairs turns). An empty string marks a turn where the
assistant spoke first. A user message with no answer after it is left out, and so is a
conversation with no assistant answer at all: `compare` has nothing to pair either.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from .schema import Message
from .turns import build_turns


def replay_rows(messages: Sequence[Message]) -> tuple[list[dict[str, Any]], int]:
    """(rows, number of conversations skipped because no assistant answered)."""
    rows: list[dict[str, Any]] = []
    skipped = 0
    for conv in build_turns(messages):
        if not conv.turns:
            skipped += 1
            continue
        rows.append(
            {
                "conversation_id": conv.conversation_id,
                "user_messages": [t.user_text for t in conv.turns],
            }
        )
    return rows, skipped


def format_replay(rows: Sequence[dict[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
