"""Canonical JSONL log schema: one message per line, with validation."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROLES = ("user", "assistant")
REQUIRED = ("conversation_id", "role", "text")
OPTIONAL = ("timestamp", "language", "elements")


class LogValidationError(ValueError):
    """Raised for an invalid log line. The message includes the line number."""

    def __init__(self, line_no: int, message: str):
        self.line_no = line_no
        super().__init__(f"line {line_no}: {message}")


@dataclass(frozen=True)
class Message:
    conversation_id: str
    role: str
    text: str
    line_no: int = 0
    timestamp: str | None = None
    language: str | None = None
    elements: list[dict[str, Any]] = field(default_factory=list)


def parse_line(raw: str, line_no: int) -> Message:
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        msg = f"invalid JSON ({exc.msg} at column {exc.colno})"
        raise LogValidationError(line_no, msg) from exc
    if not isinstance(obj, dict):
        raise LogValidationError(line_no, "each line must be a JSON object")
    missing = [k for k in REQUIRED if k not in obj]
    if missing:
        raise LogValidationError(line_no, f"missing required field(s): {', '.join(missing)}")
    unknown = sorted(set(obj) - set(REQUIRED) - set(OPTIONAL))
    if unknown:
        raise LogValidationError(line_no, f"unknown field(s): {', '.join(unknown)}")
    for key in ("conversation_id", "text"):
        if not isinstance(obj[key], str):
            raise LogValidationError(line_no, f"'{key}' must be a string")
    if not obj["conversation_id"].strip():
        raise LogValidationError(line_no, "'conversation_id' must not be empty")
    if obj["role"] not in ROLES:
        raise LogValidationError(
            line_no, f"'role' must be one of {list(ROLES)}, got {obj['role']!r}"
        )
    for key in ("timestamp", "language"):
        if obj.get(key) is not None and not isinstance(obj[key], str):
            raise LogValidationError(line_no, f"'{key}' must be a string")
    elements = obj.get("elements")
    if elements is None:
        elements = []
    if not isinstance(elements, list):
        raise LogValidationError(line_no, "'elements' must be a list")
    for i, el in enumerate(elements):
        if not isinstance(el, dict) or not isinstance(el.get("type"), str):
            raise LogValidationError(
                line_no, f"'elements[{i}]' must be an object with a string 'type'"
            )
    return Message(
        conversation_id=obj["conversation_id"],
        role=obj["role"],
        text=obj["text"],
        line_no=line_no,
        timestamp=obj.get("timestamp"),
        language=obj.get("language"),
        elements=elements,
    )


def iter_messages(lines: Iterable[str]) -> Iterator[Message]:
    for line_no, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        yield parse_line(raw, line_no)


def load_log(path: str | Path) -> list[Message]:
    """Read and validate a JSONL log. Raises LogValidationError on the first bad line."""
    with open(path, encoding="utf-8") as fh:
        return list(iter_messages(fh))


def group_conversations(messages: Iterable[Message]) -> dict[str, list[Message]]:
    """Group messages by conversation_id, keeping file order."""
    out: dict[str, list[Message]] = {}
    for m in messages:
        out.setdefault(m.conversation_id, []).append(m)
    return out
