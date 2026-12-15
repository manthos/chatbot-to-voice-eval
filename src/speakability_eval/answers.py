"""`replay`: answer saved questions with a model, to get a log of real answers.

The questions are the output of `export-replay` (or the files in `examples/support/`): one JSON
object per conversation, `{"conversation_id", "user_messages"}`. Each user message is sent to the
model together with a system message made of three parts, in this order and nothing else:

1. the text of the `--system` file (an ordinary text-chat support agent),
2. the text of the `--knowledge` file, under the heading `Knowledge base:`,
3. with `--addendum`, the text of that file, unedited, under a one-line heading.

Knowledge before addendum keeps the part shared by the runs with and without an addendum
identical. The tool adds no instruction about format, length or style of its own.

Answers go through the same client as the judges (`llm.py`): local by default, `--allow-remote`
for other hosts with redaction, cached by request, capped by `llm.max_calls`. The output is a
canonical log (`speakeval validate` accepts it), one conversation at a time, written only when
every turn of it was answered, so a stopped run can be started again with the same command: it
skips the conversations already in the file. A small file next to the output
(`FILE.meta.json`) records the model and a fingerprint of the settings; resuming with other
settings is refused, so one log never mixes answers made under different prompts or models.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .llm import (
    LLMCapError,
    LLMClient,
    LLMConfig,
    LLMError,
    LLMUnavailable,
    check_prompt_tokens,
)
from .paths import ensure_parent
from .schema import LogValidationError, group_conversations, load_log

KNOWLEDGE_HEADING = "Knowledge base:"
ADDENDUM_HEADING = "Follow these additional instructions when you write your answers:"
META_SUFFIX = ".meta.json"
QUESTION_FIELDS = ("conversation_id", "user_messages")


class QuestionError(ValueError):
    """A bad line in the questions file; the message starts with `line N:`."""


class ReplayError(ValueError):
    """The output file cannot be used (settings changed, not a log of these questions)."""


@dataclass(frozen=True)
class Question:
    conversation_id: str
    user_messages: tuple[str, ...]


def parse_questions(lines: Sequence[str]) -> list[Question]:
    out: list[Question] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise QuestionError(f"line {line_no}: invalid JSON ({exc.msg})") from exc
        if not isinstance(obj, dict):
            raise QuestionError(f"line {line_no}: each line must be a JSON object")
        missing = [k for k in QUESTION_FIELDS if k not in obj]
        if missing:
            raise QuestionError(f"line {line_no}: missing field(s): {', '.join(missing)}")
        unknown = sorted(set(obj) - set(QUESTION_FIELDS))
        if unknown:
            raise QuestionError(f"line {line_no}: unknown field(s): {', '.join(unknown)}")
        cid, msgs = obj["conversation_id"], obj["user_messages"]
        if not isinstance(cid, str) or not cid.strip():
            raise QuestionError(f"line {line_no}: 'conversation_id' must be a non-empty string")
        if cid in seen:
            raise QuestionError(f"line {line_no}: conversation_id {cid!r} appears twice")
        if not isinstance(msgs, list) or not msgs:
            raise QuestionError(f"line {line_no}: 'user_messages' must be a non-empty list")
        for i, m in enumerate(msgs):
            if not isinstance(m, str):
                raise QuestionError(f"line {line_no}: user_messages[{i}] must be a string")
            if not m.strip():
                raise QuestionError(
                    f"line {line_no}: user_messages[{i}] is empty (a turn where the assistant "
                    "spoke first cannot be replayed)"
                )
        seen.add(cid)
        out.append(Question(cid, tuple(msgs)))
    if not out:
        raise QuestionError("no questions in the file")
    return out


def load_questions(path: str | Path) -> list[Question]:
    with open(path, encoding="utf-8") as fh:
        return parse_questions(fh.read().splitlines())


def compose_system(system: str, knowledge: str, addendum: str | None = None) -> str:
    """The system message: the system text, the knowledge base, and the addendum as given."""
    parts = [system.strip(), f"{KNOWLEDGE_HEADING}\n{knowledge.strip()}"]
    if addendum is not None and addendum.strip():
        parts.append(f"{ADDENDUM_HEADING}\n{addendum.strip()}")
    return "\n\n".join(parts)


def fingerprint(config: LLMConfig, system_message: str) -> str:
    """A hash of what decides the answers: endpoint, model, effort and the system message."""
    material = {
        "base_url": config.base_url,
        "model": config.model,
        "reasoning_effort": config.reasoning_effort,
        "system": system_message,
    }
    blob = json.dumps(material, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def meta_path(out: str | Path) -> Path:
    return Path(str(out) + META_SUFFIX)


def read_meta(out: str | Path) -> dict[str, Any] | None:
    """The settings file of a replay output, or None when there is none or it is unreadable."""
    try:
        data = json.loads(meta_path(out).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


@dataclass
class ReplayResult:
    total: int
    answered: int = 0  # conversations answered in this run
    skipped: int = 0  # conversations already in the output
    failed: dict[str, str] = field(default_factory=dict)  # conversation id -> reason
    not_attempted: int = 0  # left after the endpoint went down or the cap was reached
    stopped: str | None = None  # LLMError.reason that ended the run early

    @property
    def unanswered(self) -> int:
        return len(self.failed) + self.not_attempted

    @property
    def complete(self) -> bool:
        return self.unanswered == 0


def _existing(out: Path, questions: Sequence[Question], fp: str) -> set[str]:
    """The conversation ids already answered in `out`, after checking the file belongs here."""
    meta = read_meta(out)
    if meta is None or meta.get("fingerprint") != fp:
        raise ReplayError(
            f"{out} already holds answers made with other settings (model, system prompt, "
            f"knowledge or addendum) or without a {out.name}{META_SUFFIX} file; use another --out "
            "or remove both files to start again"
        )
    try:
        convs = group_conversations(load_log(out))
    except LogValidationError as exc:
        raise ReplayError(f"{out}: {exc}; remove the file to start again") from exc
    by_id = {q.conversation_id: q for q in questions}
    for cid, msgs in convs.items():
        q = by_id.get(cid)
        if q is None:
            raise ReplayError(f"{out} has conversation {cid!r}, which is not in the questions")
        roles = [m.role for m in msgs]
        users = tuple(m.text for m in msgs if m.role == "user")
        if roles != ["user", "assistant"] * len(q.user_messages) or users != q.user_messages:
            raise ReplayError(
                f"{out}: conversation {cid!r} does not match its questions; "
                "use another --out or remove the file"
            )
    return set(convs)


def _log_lines(cid: str, turns: Sequence[tuple[str, str]]) -> str:
    rows = []
    for user, answer in turns:
        rows.append({"conversation_id": cid, "role": "user", "text": user})
        rows.append({"conversation_id": cid, "role": "assistant", "text": answer})
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def replay(
    questions: Sequence[Question],
    system_message: str,
    client: LLMClient,
    out: str | Path,
    *,
    config_fingerprint: str,
    context_tokens: int,
    progress: Callable[[str], None] | None = None,
) -> ReplayResult:
    """Answer every question not yet in `out` and append the conversations to it.

    Raises ReplayError when `out` exists but was made with other settings or other questions,
    OSError when it cannot be written. A failed turn leaves its conversation out of the file
    (so the next run asks again); an endpoint that is down or a spent call cap ends the run."""
    path = Path(out)
    ensure_parent(path)
    say = progress or (lambda _line: None)
    if path.exists() and path.stat().st_size > 0:
        done = _existing(path, questions, config_fingerprint)
    else:
        done = set()
        meta = {
            "tool": "speakeval",
            "kind": "replay",
            "model": client.model,
            "endpoint_type": client.endpoint_type,
            "fingerprint": config_fingerprint,
        }
        meta_path(path).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    result = ReplayResult(total=len(questions))
    with open(path, "a", encoding="utf-8") as fh:
        for n, q in enumerate(questions, start=1):
            tag = f"[{n}/{len(questions)}] {q.conversation_id}"
            if q.conversation_id in done:
                result.skipped += 1
                say(f"{tag}: already answered")
                continue
            if result.stopped:
                result.not_attempted += 1
                continue
            history: list[dict[str, str]] = [{"role": "system", "content": system_message}]
            turns: list[tuple[str, str]] = []
            cached = True
            try:
                for text in q.user_messages:
                    history.append({"role": "user", "content": text})
                    chars = sum(len(m["content"]) for m in history)
                    reply = client.complete_text(
                        history,
                        check_tokens=lambda used, c=chars: check_prompt_tokens(
                            used, c, context_tokens
                        ),
                    )
                    cached = cached and reply.cached
                    history.append({"role": "assistant", "content": reply.value})
                    turns.append((text, reply.value))
            except LLMError as exc:
                result.failed[q.conversation_id] = exc.reason
                say(f"{tag}: FAILED ({exc.reason})")
                if isinstance(exc, LLMCapError | LLMUnavailable):
                    result.stopped = exc.reason
                continue
            fh.write(_log_lines(q.conversation_id, turns))
            fh.flush()
            result.answered += 1
            say(f"{tag}: answered" + (" (from cache)" if cached else ""))
    return result


def format_result(result: ReplayResult, client: LLMClient, out: str | Path) -> str:
    s = client.stats
    lines = [
        f"Replay: {result.total} conversation(s); answered {result.answered}, "
        f"already in the file {result.skipped}, failed {len(result.failed)}"
        + (f", not attempted {result.not_attempted}" if result.not_attempted else ""),
        f"  model {client.model} ({client.endpoint_type})  calls {s.calls}  "
        f"cache hits {s.cache_hits}  retries {s.retries}",
    ]
    if s.failure_reasons:
        lines.append(
            "  failures: " + ", ".join(f"{k} {v}" for k, v in sorted(s.failure_reasons.items()))
        )
    config = getattr(client, "config", None)
    if s.failure_reasons.get("timeout") and isinstance(config, LLMConfig):
        lines.append(
            f"  {s.failure_reasons['timeout']} call(s) timed out after "
            f"{config.effective_timeout():g} s: raise llm.timeout_seconds in the config, or use "
            "a smaller model"
        )
    if s.usage_unreported:
        lines.append(
            f"  WARNING: {s.usage_unreported} reply(ies) carried no prompt token count, so a "
            "prompt cut by the context window could not be detected"
        )
    if result.stopped == "over_cap":
        lines.append("  stopped: the call cap (llm.max_calls) was reached")
    elif result.stopped == "endpoint_down":
        lines.append("  stopped: the endpoint failed several calls in a row")
    lines.append(f"Answers: {out}")
    if result.complete:
        lines.append("All questions are answered.")
    else:
        lines.append(
            f"{result.unanswered} question(s) are unanswered: run the same command again to "
            "answer them (the ones already in the file are kept)."
        )
    return "\n".join(lines)
