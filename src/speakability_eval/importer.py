"""`import`: convert a chat log from another format to the canonical JSONL.

Offline and deterministic: nothing here talks to a model or the network. Four readers
(`openai`, `jsonl`, `transcript`, `csv`) produce raw conversations; one shared step skips the
system, developer and tool messages and the empty ones (counting them), fills in conversation
ids, optionally samples conversations and redacts, and writes one canonical message per line.
Text is otherwise kept as it is: markup is part of what the metrics read.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from . import scoring
from .llm import redact_counted
from .paths import ensure_parent
from .schema import LogValidationError, iter_messages

FORMATS = ("auto", "openai", "transcript", "csv", "jsonl")
REDACT_KINDS = ("email", "phone", "card", "id")
REDACT_NOTICE = (
    "Redaction is heuristic and not a privacy guarantee: it misses unusual formats, names and "
    "free-text details. Read the output before you share it."
)


class ImportFormatError(ValueError):
    """The input cannot be imported. The message names the file, the place and what was expected."""

    def __init__(self, path: str, where: str | None, message: str):
        self.path, self.where, self.detail = path, where, message
        super().__init__(f"{path}: {where}: {message}" if where else f"{path}: {message}")


# --- roles ---------------------------------------------------------------------------------

_ROLE_WORDS = {
    "user": "user human customer client caller visitor end_user enduser",
    "assistant": "assistant ai bot agent model chatbot gpt chatgpt claude gemini copilot support",
    "system": "system sys",
    "developer": "developer",
    "tool": "tool function tool_call tool_calls tool_result tool_response observation",
}
_ROLE_BY_WORD = {w: kind for kind, words in _ROLE_WORDS.items() for w in words.split()}
# A line of a transcript starts a message only when it begins with one of these labels. The set
# is smaller than the role words above ("Model:" or "Support:" are likely to open a line inside
# an answer), and adds Q and A.
_LABEL_WORDS = {
    "user": "user human customer client caller visitor end_user q",
    "assistant": "assistant ai bot agent chatbot gpt chatgpt claude gemini copilot a",
    "system": "system",
    "developer": "developer",
    "tool": "tool",
}
_LABEL_BY_WORD = {w: kind for kind, words in _LABEL_WORDS.items() for w in words.split()}
SKIPPED_ROLES = ("system", "developer", "tool")


def _word(value: str) -> str:
    return re.sub(r"[\s-]+", "_", value.strip().strip(":").strip().lower())


def map_role(value: str) -> str | None:
    """user, assistant, system, developer or tool for a role word of any common spelling."""
    return _ROLE_BY_WORD.get(_word(value))


# --- intermediate shapes -------------------------------------------------------------------


@dataclass
class RawMessage:
    role: str  # user | assistant | system | developer | tool
    text: str
    timestamp: str | None = None
    language: str | None = None
    elements: list[dict[str, Any]] | None = None


@dataclass
class RawConversation:
    cid: str | None
    messages: list[RawMessage]


@dataclass
class Parsed:
    conversations: list[RawConversation]
    detail: str
    non_text_parts: int = 0  # parts of a content list that were not text (images, calls)
    ignored_lines: int = 0  # transcript lines outside any message
    notes: list[str] = field(default_factory=list)


def _clean(text: str) -> str:
    """CRLF and CR become LF; a lone surrogate (it cannot be written as UTF-8) becomes U+FFFD."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return text


def _describe(value: Any) -> str:
    if isinstance(value, bool):
        return "a boolean"
    if value is None:
        return "null"
    return {
        dict: "an object",
        list: "a list",
        str: "a string",
        int: "a number",
        float: "a number",
    }.get(type(value), type(value).__name__)


# --- JSON: the openai and jsonl formats ----------------------------------------------------

_ROLE_KEYS = ("role", "from", "speaker", "author", "sender")
_TEXT_KEYS = ("content", "text", "value", "message", "body")
_WRAPPER_ID_KEYS = ("conversation_id", "id", "conversation", "session_id", "chat_id", "thread_id")
_MESSAGE_ID_KEYS = ("conversation_id", "conversation", "session_id", "chat_id", "thread_id")
_TIME_KEYS = ("timestamp", "created_at", "time", "date")
_TEXT_PART_TYPES = (None, "text", "input_text", "output_text")
_TOOL_KEYS = ("tool_calls", "function_call", "tool_call_id")


def _json_error(path: str, where: str, exc: json.JSONDecodeError) -> ImportFormatError:
    return ImportFormatError(path, where, f"invalid JSON ({exc.msg} at column {exc.colno})")


def read_json(text: str, path: str) -> tuple[str, Any]:
    """("doc", value) for one JSON value, or ("lines", [(line number, value), ...]) for JSONL."""
    try:
        return "doc", json.loads(text)
    except json.JSONDecodeError as whole:
        failure = whole
    except RecursionError:
        raise ImportFormatError(path, None, "JSON is nested too deeply to read") from None
    values: list[tuple[int, Any]] = []
    first = True
    for n, raw in enumerate(text.split("\n"), start=1):
        if not raw.strip():
            continue
        try:
            values.append((n, json.loads(raw)))
        except json.JSONDecodeError as exc:
            if first:  # not JSONL: report where the document itself breaks
                raise _json_error(path, f"line {failure.lineno}", failure) from None
            raise ImportFormatError(
                path,
                f"line {n}",
                f"invalid JSON ({exc.msg} at column {exc.colno}); expected one JSON value per line",
            ) from None
        first = False
    return "lines", values


def _is_message(item: Any) -> bool:
    return isinstance(item, dict) and any(k in item for k in _ROLE_KEYS)


def _is_conversation(item: Any) -> bool:
    """A list of messages, or an object that wraps them ("messages" or "conversations")."""
    return isinstance(item, list) or (
        isinstance(item, dict) and ("messages" in item or "conversations" in item)
    )


def _id_of(obj: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        v = obj.get(key)
        if isinstance(v, str) and v.strip():
            return v
        if isinstance(v, int) and not isinstance(v, bool):
            return str(v)
    return None


def _role_of(obj: dict[str, Any], path: str, where: str) -> str:
    for key in _ROLE_KEYS:
        if key not in obj:
            continue
        value = obj[key]
        if isinstance(value, dict):
            value = value.get("role")
        if not isinstance(value, str):
            raise ImportFormatError(
                path,
                where,
                f'expected "{key}" to be a string such as "user", got {_describe(value)}',
            )
        role = map_role(value)
        if role is None:
            raise ImportFormatError(
                path,
                where,
                f'expected a role such as "user" or "assistant" in "{key}", got {value!r} '
                "(user: human, customer; assistant: ai, bot, agent, model; "
                "skipped: system, developer, tool)",
            )
        return role
    raise ImportFormatError(
        path, where, 'expected a message with a "role" (or from, speaker, author)'
    )


def _part_text(part: Any, dropped: list[int]) -> list[str]:
    if isinstance(part, str):
        return [part]
    if isinstance(part, list):
        return [t for p in part for t in _part_text(p, dropped)]
    if isinstance(part, dict) and part.get("type") in _TEXT_PART_TYPES:
        value = part.get("text", part.get("value"))
        if isinstance(value, dict):
            value = value.get("value")
        if isinstance(value, str):
            return [value]
    dropped[0] += 1
    return []


def _content(obj: dict[str, Any], path: str, where: str, dropped: list[int]) -> str:
    for key in _TEXT_KEYS:
        if key in obj:
            value = obj[key]
            break
    else:
        if any(k in obj for k in _TOOL_KEYS):
            return ""
        raise ImportFormatError(
            path, where, 'expected the text in "content" (or text, value, message, body)'
        )
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list | dict):
        return "\n".join(_part_text(value, dropped))
    raise ImportFormatError(
        path, where, f'expected "{key}" to be a string or a list of parts, got {_describe(value)}'
    )


def _timestamp(obj: dict[str, Any]) -> str | None:
    for key in _TIME_KEYS:
        v = obj.get(key)
        if isinstance(v, str) and v.strip():
            return v
        if isinstance(v, int | float) and not isinstance(v, bool):
            return str(v)
    return None


def _message(
    obj: dict[str, Any], path: str, where: str, dropped: list[int], *, extras: bool
) -> RawMessage:
    msg = RawMessage(
        _role_of(obj, path, where), _content(obj, path, where, dropped), _timestamp(obj)
    )
    if extras:  # the jsonl reader keeps the canonical optional fields
        language = obj.get("language")
        if language is not None and not isinstance(language, str):
            raise ImportFormatError(
                path, where, f'expected "language" to be a string, got {_describe(language)}'
            )
        elements = obj.get("elements")
        if elements is not None and (
            not isinstance(elements, list)
            or not all(isinstance(e, dict) and isinstance(e.get("type"), str) for e in elements)
        ):
            raise ImportFormatError(
                path, where, 'expected "elements" to be a list of objects with a string "type"'
            )
        msg.language, msg.elements = language, elements
    return msg


def _conversation(
    item: Any,
    path: str,
    where: str,
    dropped: list[int],
    *,
    extras: bool,
    allow_nested: bool = True,
) -> list[RawConversation]:
    """One conversation from {"messages": [...]}, a list of messages, or a ShareGPT-style
    {"id": ..., "conversations": [{"from": ..., "value": ...}]}; several from {"conversations":
    [{"messages": ...}, ...]}."""
    cid = None
    if isinstance(item, dict):
        cid = _id_of(item, _WRAPPER_ID_KEYS)
        if "messages" in item:
            raw = item["messages"]
        elif isinstance(item.get("conversations"), list):
            raw = item["conversations"]
            if raw and not _is_message(raw[0]):
                if not allow_nested:
                    raise ImportFormatError(
                        path, where, 'expected a list of messages in "messages"'
                    )
                out: list[RawConversation] = []
                for i, sub in enumerate(raw, start=1):
                    here = f"{where}, conversation {i}"
                    out += _conversation(
                        sub, path, here, dropped, extras=extras, allow_nested=False
                    )
                return out
        else:
            raw = None
        if not isinstance(raw, list):
            raise ImportFormatError(
                path, where, f'expected "messages" to be a list of messages, got {_describe(raw)}'
            )
    else:
        raw = item
    msgs = []
    for j, m in enumerate(raw, start=1):
        here = f"{where}, message {j}"
        if not _is_message(m):
            raise ImportFormatError(
                path,
                here,
                f'expected a message object with a "role" and "content", got {_describe(m)}',
            )
        msgs.append(_message(m, path, here, dropped, extras=extras))
    return [RawConversation(cid, msgs)]


def parse_json(text: str, path: str, *, flat: bool = False) -> Parsed:
    """The `openai` reader (`flat=False`) takes any of the shapes of `_conversation` and flat
    messages; the `jsonl` reader (`flat=True`) takes one message object per line."""
    kind, data = read_json(text, path)
    if kind == "doc" and flat and isinstance(data, dict):  # a JSONL file of one line
        kind, data = "lines", [(text[: len(text) - len(text.lstrip())].count("\n") + 1, data)]
    if kind == "doc":
        if flat:
            raise ImportFormatError(
                path, None, "expected one message object per line (JSONL), got one JSON document"
            )
        items = [(None, i, x) for i, x in enumerate(data if isinstance(data, list) else [data], 1)]
        detail = "one JSON document"
    else:
        items = [(n, i, x) for i, (n, x) in enumerate(data, start=1)]
        detail = "JSON lines" if flat else "JSON lines (one conversation or message per line)"
    dropped = [0]
    convs: list[RawConversation] = []
    by_id: dict[str, RawConversation] = {}
    anonymous: RawConversation | None = None
    for line_no, index, item in items:
        where = f"line {line_no}" if line_no else f"item {index}"
        if not _is_conversation(item) and _is_message(item):
            msg = _message(item, path, where, dropped, extras=flat)
            cid = _id_of(item, _MESSAGE_ID_KEYS)
            if cid is None:
                if anonymous is None:
                    anonymous = RawConversation(None, [])
                    convs.append(anonymous)
                conv = anonymous
            elif cid in by_id:
                conv = by_id[cid]
            else:
                conv = by_id[cid] = RawConversation(cid, [])
                convs.append(conv)
            conv.messages.append(msg)
        elif flat:
            raise ImportFormatError(
                path,
                where,
                'expected a message object with "role" and "text", '
                f"got {_describe(item)}; use --format openai for conversations",
            )
        elif _is_conversation(item):
            convs += _conversation(item, path, where, dropped, extras=False)
        else:
            raise ImportFormatError(
                path,
                where,
                'expected a message (with "role" and "content") or a conversation '
                f'(with "messages"), got {_describe(item)}',
            )
    return Parsed(convs, detail, non_text_parts=dropped[0])


def _json_format(kind: str, data: Any) -> str:
    """Which JSON reader auto-detection picks."""
    if kind == "doc":
        return "openai"
    flat = all(_is_message(x) for _, x in data)
    keyed = any(isinstance(x, dict) and ("text" in x or "conversation_id" in x) for _, x in data)
    return "jsonl" if flat and keyed else "openai"


# --- CSV -----------------------------------------------------------------------------------

_CSV_NAMES = {
    "conversation": tuple(
        "conversation_id conversation conv_id session_id session chat_id chat thread_id thread "
        "ticket_id ticket dialog_id dialogue_id call_id".split()
    ),
    "role": tuple("role speaker sender author from participant actor party".split()),
    "text": tuple("text content message body utterance msg transcript".split()),
    "timestamp": tuple("timestamp time datetime created_at date ts sent_at created".split()),
}
_CSV_OPTION = {
    "conversation": "--col-conversation",
    "role": "--col-role",
    "text": "--col-text",
    "timestamp": "--col-timestamp",
}
_CSV_FIELD_LIMIT = 1 << 24


def _csv_delimiter(text: str) -> str:
    first = text.lstrip("\r\n").split("\n", 1)[0]
    best, width = ",", 1
    for d in ",;\t|":
        try:
            n = len(next(csv.reader([first], delimiter=d)))
        except (csv.Error, StopIteration):
            continue
        if n > width:
            best, width = d, n
    return best


def csv_columns(
    header: list[str], wanted: dict[str, str | None], path: str, where: str = "row 1"
) -> dict[str, int | None]:
    """Index of the conversation, role, text and timestamp columns: the name given with
    --col-*, else the first usual name found in the header."""
    named = {_word(h): i for i, h in reversed(list(enumerate(header)))}
    found: dict[str, int | None] = {}
    for kind, option in wanted.items():
        if option:
            exact = [i for i, h in enumerate(header) if h == option]
            if exact:
                found[kind] = exact[0]
            elif _word(option) in named:
                found[kind] = named[_word(option)]
            elif option.isdigit() and 1 <= int(option) <= len(header):
                found[kind] = int(option) - 1
            else:
                raise ImportFormatError(
                    path,
                    where,
                    f"{_CSV_OPTION[kind]} {option!r} is not a column; the header has: "
                    + ", ".join(repr(h) for h in header),
                )
        else:
            found[kind] = next((named[n] for n in _CSV_NAMES[kind] if n in named), None)
    for kind in ("role", "text"):
        if found[kind] is None:
            raise ImportFormatError(
                path,
                where,
                f"expected a {kind} column (one of {', '.join(_CSV_NAMES[kind][:4])}, ...) "
                f"or {_CSV_OPTION[kind]}; the header has: " + ", ".join(repr(h) for h in header),
            )
    used = [i for i in found.values() if i is not None]
    if len(used) != len(set(used)):
        raise ImportFormatError(path, where, "two of the columns are the same column")
    return found


def _csv_label(header: list[str], found: dict[str, int | None]) -> str:
    return ", ".join(
        f"{k}={header[i]!r}" if i is not None else f"{k}=none" for k, i in found.items()
    )


def parse_csv(text: str, path: str, cols: dict[str, str | None] | None = None) -> Parsed:
    wanted = {k: None for k in _CSV_NAMES} | (cols or {})
    delimiter = _csv_delimiter(text)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    old_limit = csv.field_size_limit(_CSV_FIELD_LIMIT)
    header: list[str] | None = None
    found: dict[str, int | None] = {}
    convs: dict[str, RawConversation] = {}
    anonymous = RawConversation(None, [])
    row_no, last_line = 0, 0
    try:
        for row in reader:
            row_no += 1
            first_line, last_line = last_line + 1, reader.line_num
            where = f"row {row_no}" + (f" (line {first_line})" if first_line != row_no else "")
            if not any(cell.strip() for cell in row):
                continue
            if header is None:
                header = [c.strip() for c in row]
                found = csv_columns(header, wanted, path, where)
                continue
            role_i, text_i, conv_i, time_i = (
                found["role"],
                found["text"],
                found["conversation"],
                found["timestamp"],
            )
            assert role_i is not None and text_i is not None
            need = max(i for i in (role_i, text_i, conv_i) if i is not None) + 1
            if len(row) < need:
                raise ImportFormatError(
                    path,
                    where,
                    f"has {len(row)} column(s), expected at least {need} "
                    f"(the header has {len(header)}: {_csv_label(header, found)})",
                )
            role = map_role(row[role_i])
            if role is None:
                raise ImportFormatError(
                    path,
                    where,
                    f"expected a role such as user or assistant in column {header[role_i]!r}, "
                    f"got {row[role_i]!r}",
                )
            conv = anonymous
            if conv_i is not None:
                cid = row[conv_i]
                if not cid.strip():
                    raise ImportFormatError(
                        path,
                        where,
                        f"expected a conversation id in column {header[conv_i]!r}, "
                        "got an empty cell",
                    )
                conv = convs.setdefault(cid, RawConversation(cid, []))
            ts = row[time_i].strip() or None if time_i is not None and time_i < len(row) else None
            conv.messages.append(RawMessage(role, row[text_i], ts))
    except csv.Error as exc:
        raise ImportFormatError(
            path, f"line {reader.line_num}", f"invalid CSV ({exc}); expected a delimited table"
        ) from None
    finally:
        csv.field_size_limit(old_limit)
    if header is None:
        raise ImportFormatError(
            path, None, "no header row: expected a first row naming the columns"
        )
    detail = f"delimiter {delimiter!r}, columns: {_csv_label(header, found)}"
    notes = []
    if found["conversation"] is None:
        notes.append("no conversation column: every row is taken as one conversation")
        return Parsed([anonymous], detail, notes=notes)
    return Parsed(list(convs.values()), detail, notes=notes)


def _csv_header(text: str, path: str) -> tuple[list[str], str | None]:
    """The header row, and why it does not name a role and a text column (None: it does)."""
    first = text.lstrip("\r\n").split("\n", 1)[0]
    try:
        header = [c.strip() for c in next(csv.reader([first], delimiter=_csv_delimiter(text)))]
    except (csv.Error, StopIteration):
        return [], "not a table"
    try:
        csv_columns(header, {k: None for k in _CSV_NAMES}, path)
    except ImportFormatError as exc:
        return header, exc.detail
    return header, None if len(header) >= 2 else "one column"


# --- transcripts ---------------------------------------------------------------------------

_FENCE = re.compile(r"^\s*(?:```|~~~)")
_SEPARATOR = re.compile(r"^\s*(?:-{3,}|={3,}|\*{3,}|_{3,})\s*$")
_LABEL = re.compile(
    r"^[ \t]*(?:[\[(](?P<ts>[^\])\n]*\d[^\])\n]*)[\])][ \t]*)?"
    r"(?P<open>\*\*|__)?(?P<label>[A-Za-z][A-Za-z _-]{0,24}?)(?:\*\*|__)?[ \t]*[:：]"
    r"(?(open)(?:\*\*|__)?)[ \t]*(?P<rest>.*)$"  # "**User:** hi", not "Bot: **bold**"
)


def _label_of(line: str) -> tuple[str, str | None, str] | None:
    m = _LABEL.match(line)
    if not m:
        return None
    role = _LABEL_BY_WORD.get(_word(m["label"]))
    if role is None:
        return None
    return role, (m["ts"] or "").strip() or None, m["rest"]


def parse_transcript(text: str, path: str) -> Parsed:
    """Plain text with "User:" / "Assistant:" style labels.

    A line that starts with a known label starts a message; the lines after it, blank ones
    included, belong to it until the next label. Conversations are separated by a `---` line or
    by two or more blank lines. When the file has no `---` and writes each conversation as
    consecutive lines (some paragraph holds two labels), a single blank line separates them.
    A separator counts only where the next line is a label, and not inside a code fence.
    """
    # (kind, line, protected, label): kind is label, blank, sep or text; protected: in a code fence
    recs: list[tuple[str, str, bool, tuple[str, str | None, str] | None]] = []
    in_fence = False
    for line in _clean(text).split("\n"):
        label = _label_of(line)
        if label:
            in_fence = False  # a stray fence must not swallow the rest of the file
            recs.append(("label", line, False, label))
        elif _FENCE.match(line):
            in_fence = not in_fence
            recs.append(("text", line, True, None))
        elif in_fence:
            recs.append(("text", line, True, None))
        elif not line.strip():
            recs.append(("blank", line, False, None))
        elif _SEPARATOR.match(line):
            recs.append(("sep", line, False, None))
        else:
            recs.append(("text", line, False, None))
    if not any(r[0] == "label" for r in recs):
        raise ImportFormatError(
            path,
            None,
            "no message labels found: expected lines starting with a label and a colon, such as "
            '"User:", "Human:", "Customer:", "Assistant:", "AI:", "Bot:" or "Agent:"',
        )
    has_sep = any(r[0] == "sep" for r in recs)
    paragraph_labels, dense = 0, False
    for kind, _, _, _ in recs:
        if kind in ("blank", "sep"):
            paragraph_labels = 0
        elif kind == "label":
            paragraph_labels += 1
            dense = dense or paragraph_labels >= 2
    one_blank_splits = dense and not has_sep

    def strip_tail(lines: list[tuple[str, str, bool]]) -> tuple[int, bool]:
        blanks, sep = 0, False
        while lines and lines[-1][0] in ("blank", "sep") and not lines[-1][2]:
            kind = lines.pop()[0]
            blanks += kind == "blank"
            sep = sep or kind == "sep"
        return blanks, sep

    convs: list[RawConversation] = []
    current: RawConversation | None = None
    open_msg: tuple[str, str | None, list[tuple[str, str, bool]]] | None = None
    ignored = 0
    reasons: Counter[str] = Counter()

    def close_message() -> tuple[int, bool]:
        nonlocal open_msg
        if open_msg is None or current is None:
            return 0, False
        role, ts, lines = open_msg
        tail = strip_tail(lines)
        current.messages.append(RawMessage(role, "\n".join(t for _, t, _ in lines).strip(), ts))
        open_msg = None
        return tail

    for kind, line, protected, label in recs:
        if label:
            blanks, sep = close_message()
            boundary = sep or blanks >= 2 or (one_blank_splits and blanks >= 1)
            if current is not None and boundary:
                reasons["'---' lines" if sep else "blank lines"] += 1
            if current is None or boundary:
                current = RawConversation(None, [])
                convs.append(current)
            role, ts, rest = label
            open_msg = (role, ts, [("text", rest, False)])
        elif open_msg is not None:
            open_msg[2].append((kind, line, protected))
        elif kind == "text":
            ignored += 1
    close_message()
    detail = (
        "conversations split on " + " and ".join(sorted(reasons))
        if reasons
        else "one conversation, no separators"
    )
    return Parsed(convs, detail, ignored_lines=ignored)


# --- detection -----------------------------------------------------------------------------


def detect(text: str, path: str) -> str:
    """The format of `text`: openai, jsonl, csv or transcript. Raises when none fits."""
    json_error: ImportFormatError | None = None
    if text.lstrip()[:1] in ("{", "["):
        try:
            kind, data = read_json(text, path)
            return _json_format(kind, data)
        except ImportFormatError as exc:
            json_error = exc
    header, csv_problem = _csv_header(text, path)
    if csv_problem is None:
        return "csv"
    if any(_label_of(line) for line in _clean(text).split("\n")):
        return "transcript"
    if json_error is not None:
        raise json_error
    hint = (
        f" As CSV, the header {', '.join(repr(h) for h in header)} names no role or text column: "
        "use --format csv with --col-role and --col-text."
        if len(header) >= 2
        else ""
    )
    raise ImportFormatError(
        path,
        None,
        'could not tell the format: it is not JSON, has no "User:" / "Assistant:" lines '
        f"and is not a CSV with a role and a text column.{hint} Pass --format to choose.",
    )


# --- conversion ----------------------------------------------------------------------------


@dataclass
class ImportResult:
    format: str = ""
    detected: bool = False
    detail: str = ""
    conversations_read: int = 0
    messages_read: int = 0
    skipped: Counter[str] = field(default_factory=Counter)  # system, developer, tool
    empty: Counter[str] = field(default_factory=Counter)  # user, assistant
    dropped_conversations: int = 0  # nothing left after skipping
    non_text_parts: int = 0
    ignored_lines: int = 0
    generated_ids: int = 0
    renamed_ids: int = 0
    sampled_from: int | None = None
    sample_size: int | None = None
    seed: int | None = None
    redacted: bool = False
    redactions: Counter[str] = field(default_factory=Counter)
    ids_replaced: int = 0  # conversation ids that held something redaction would remove
    conversations: int = 0
    messages: int = 0
    by_role: Counter[str] = field(default_factory=Counter)
    warnings: list[str] = field(default_factory=list)


_CARD = re.compile(
    r"(?<![\w-])(?:"
    rf"\d{{{scoring.REDACT_CARD_MIN_DIGITS},{scoring.REDACT_CARD_MAX_DIGITS}}}"
    r"|\d{4}(?:[ -]\d{4}){3}(?:[ -]\d{1,3})?"  # 4-4-4-4 (and 19-digit cards)
    r"|\d{4}[ -]\d{6}[ -]\d{5}"  # 4-6-5
    r")(?![\w-])"
)


class Redactor:
    """The redaction of `llm.redact`, plus card-like numbers, with a count per kind."""

    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()

    def text(self, value: str) -> str:
        def card(_: re.Match[str]) -> str:
            self.counts["card"] += 1
            return "[card]"

        value = _CARD.sub(card, value)
        value, counts = redact_counted(value)
        self.counts.update(counts)
        return value

    def value(self, obj: Any) -> Any:
        """Redact every string inside a JSON value (the `elements` of a message)."""
        if isinstance(obj, str):
            return self.text(obj)
        if isinstance(obj, list):
            return [self.value(x) for x in obj]
        if isinstance(obj, dict):
            return {k: self.value(v) for k, v in obj.items()}
        return obj


def _rank(cid: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}\0{cid}".encode()).hexdigest()


def _parse(text: str, path: str, fmt: str, cols: dict[str, str | None]) -> Parsed:
    if fmt == "csv":
        return parse_csv(text, path, cols)
    if fmt == "transcript":
        return parse_transcript(text, path)
    return parse_json(text, path, flat=fmt == "jsonl")


def convert(
    text: str,
    path: str,
    *,
    fmt: str = "auto",
    cols: dict[str, str | None] | None = None,
    redact: bool = False,
    sample: int | None = None,
    seed: int = scoring.IMPORT_DEFAULT_SEED,
) -> tuple[list[str], ImportResult]:
    """The canonical JSONL lines for `text`, and what was done."""
    if not text.strip():
        raise ImportFormatError(path, None, "the file is empty: expected a chat log to convert")
    result = ImportResult()
    if fmt == "auto" and cols and any(cols.values()):
        fmt = "csv"  # a --col-* option can only mean csv
    elif fmt == "auto":
        fmt, result.detected = detect(text, path), True
    if fmt != "csv" and cols and any(cols.values()):
        raise ImportFormatError(
            path, None, f"--col-* options apply to csv input only, but the input is {fmt}"
        )
    parsed = _parse(text, path, fmt, cols or {})
    result.format, result.detail = fmt, parsed.detail
    result.non_text_parts, result.ignored_lines = parsed.non_text_parts, parsed.ignored_lines
    result.warnings += parsed.notes
    result.conversations_read = len(parsed.conversations)

    # keep user and assistant messages with text; count the rest
    kept: list[tuple[int, RawConversation]] = []
    for position, conv in enumerate(parsed.conversations, start=1):
        result.messages_read += len(conv.messages)
        messages = []
        for m in conv.messages:
            if m.role in SKIPPED_ROLES:
                result.skipped[m.role] += 1
            elif not m.text.strip():
                result.empty[m.role] += 1
            else:
                messages.append(m)
        if messages:
            conv.messages = messages
            kept.append((position, conv))
        else:
            result.dropped_conversations += 1
    if not kept:
        raise ImportFormatError(
            path,
            None,
            "nothing to import: no user or assistant message with text "
            f"({result.messages_read} message(s) read, {sum(result.skipped.values())} skipped as "
            f"system, developer or tool, {sum(result.empty.values())} empty)",
        )

    redactor = Redactor() if redact else None
    result.redacted = redact
    if redactor is not None:  # an id that holds an email or number is not kept
        for _, conv in kept:
            if conv.cid is not None and redactor.text(conv.cid) != conv.cid:
                conv.cid, result.ids_replaced = None, result.ids_replaced + 1
        redactor.counts.clear()

    # ids: explicit ones as they are (a repeated one gets a suffix), the others generated
    width = max(scoring.IMPORT_ID_MIN_DIGITS, len(str(len(parsed.conversations))))
    used: set[str] = set()
    ids: dict[int, str] = {}
    for position, conv in kept:
        if conv.cid is None:
            continue
        cid, n = conv.cid, 1
        while cid in used:
            n += 1
            cid = f"{conv.cid}-{n}"
        result.renamed_ids += cid != conv.cid
        used.add(cid)
        ids[position] = cid
    for position, conv in kept:
        if conv.cid is None:
            cid, n = f"{scoring.IMPORT_ID_PREFIX}{position:0{width}d}", 1
            while cid in used:
                n += 1
                cid = f"{scoring.IMPORT_ID_PREFIX}{position:0{width}d}-{n}"
            used.add(cid)
            ids[position] = cid
            result.generated_ids += 1
    if result.renamed_ids:
        result.warnings.append(
            f"{result.renamed_ids} conversation id(s) were used twice and got a numeric suffix"
        )

    if sample is not None:
        result.sampled_from, result.sample_size, result.seed = len(kept), sample, seed
        if sample < len(kept):
            chosen = sorted(kept, key=lambda k: _rank(ids[k[0]], seed))[:sample]
            keep = {p for p, _ in chosen}
            kept = [k for k in kept if k[0] in keep]

    lines: list[str] = []
    for position, conv in kept:
        for m in conv.messages:
            body = _clean(m.text)
            elements = m.elements
            if redactor is not None:
                body = redactor.text(body)
                elements = redactor.value(elements) if elements else elements
            record: dict[str, Any] = {
                "conversation_id": ids[position],
                "role": m.role,
                "text": body,
            }
            if m.timestamp:
                record["timestamp"] = m.timestamp
            if m.language:
                record["language"] = m.language
            if elements:
                record["elements"] = elements
            lines.append(json.dumps(record, ensure_ascii=False))
            result.by_role[m.role] += 1
    result.conversations, result.messages = len(kept), len(lines)
    if redactor is not None:
        result.redactions = redactor.counts

    users = {p for p, c in kept if any(m.role == "user" for m in c.messages)}
    if not result.by_role["user"]:
        result.warnings.append(
            "no user messages: this looks like an assistant-only export. interruption_robustness "
            "needs the user text, and compare pairs turns on it"
        )
    elif len(users) < len(kept):
        result.warnings.append(
            f"{len(kept) - len(users)} of {len(kept)} conversation(s) have no user message"
        )
    if not result.by_role["assistant"]:
        result.warnings.append("no assistant messages: there is nothing to score")
    if result.non_text_parts:
        result.warnings.append(
            f"{result.non_text_parts} non-text content part(s) (images, calls, ...) were dropped"
        )
    if result.ignored_lines:
        result.warnings.append(
            f"{result.ignored_lines} line(s) outside any message were ignored "
            "(text before the first label)"
        )
    try:  # whatever happens above, the output must be a valid log
        list(iter_messages(lines))
    except LogValidationError as exc:
        raise ImportFormatError(
            path, None, f"internal error: the output is not a valid log ({exc})"
        ) from None
    return lines, result


def import_file(
    path: str,
    out: str,
    *,
    fmt: str = "auto",
    cols: dict[str, str | None] | None = None,
    redact: bool = False,
    sample: int | None = None,
    seed: int = scoring.IMPORT_DEFAULT_SEED,
) -> ImportResult:
    """Read `path`, write the canonical log to `out`. Raises ImportFormatError or OSError."""
    if fmt not in FORMATS:
        raise ImportFormatError(path, None, f"unknown format {fmt!r}: expected one of {FORMATS}")
    with open(path, "rb") as fh:
        raw = fh.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ImportFormatError(
            path, None, f"not UTF-8 text (invalid byte at offset {exc.start}): re-save it as UTF-8"
        ) from None
    if os.path.exists(out) and os.path.samefile(path, out):
        raise ImportFormatError(path, None, "--out is the input file: choose another output path")
    lines, result = convert(text, path, fmt=fmt, cols=cols, redact=redact, sample=sample, seed=seed)
    ensure_parent(out)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return result


# --- console text --------------------------------------------------------------------------


def _counts(counter: Counter[str], order: Iterable[str]) -> str:
    return ", ".join(f"{counter[k]} {k}" for k in order)


def format_result(result: ImportResult, path: str, out: str) -> str:
    how = "detected" if result.detected else "chosen"
    lines = [
        f"Imported {path} -> {out}",
        f"Format: {result.format} ({how}; {result.detail})",
        f"Read {result.conversations_read} conversation(s), {result.messages_read} message(s).",
        f"Skipped: {_counts(result.skipped, SKIPPED_ROLES)}; "
        f"{sum(result.empty.values())} with empty text"
        + (f" ({_counts(result.empty, sorted(result.empty))})" if result.empty else "")
        + ".",
    ]
    if result.dropped_conversations:
        lines.append(f"Dropped {result.dropped_conversations} conversation(s) with nothing left.")
    if result.generated_ids:
        lines.append(
            f"Generated ids for {result.generated_ids} conversation(s) "
            f"({scoring.IMPORT_ID_PREFIX}NNNN, by position in the input)."
        )
    if result.sample_size is not None:
        lines.append(
            f"Sampled {min(result.sample_size, result.sampled_from or 0)} of "
            f"{result.sampled_from} conversation(s) (seed {result.seed})."
        )
    if result.redacted:
        lines.append(
            "Redacted (heuristic): "
            + _counts(result.redactions, REDACT_KINDS)
            + (
                f"; {result.ids_replaced} conversation id(s) replaced"
                if result.ids_replaced
                else ""
            )
            + "."
        )
        lines.append(REDACT_NOTICE)
    lines.append(
        f"Wrote {result.messages} message(s) ({result.by_role['user']} user, "
        f"{result.by_role['assistant']} assistant) in {result.conversations} conversation(s)."
    )
    lines += [f"WARNING: {w}" for w in result.warnings]
    return "\n".join(lines)
