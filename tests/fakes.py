"""A scripted stand-in for the LLM client: no sockets, no model."""

import json

from speakability_eval.llm import Completion, LLMError, LLMStats, parse_reply


class FakeClient:
    """Implements the `LLMClient` shape. `responder` gets the decoded user payload
    ({"question", "heard", "full_answer"}) and returns a raw reply or an exception."""

    def __init__(self, responder, model="fake-model", endpoint_type="local"):
        self.responder = responder
        self.model = model
        self.endpoint_type = endpoint_type
        self.stats = LLMStats()
        self.payloads = []

    def complete(self, messages, validate, *, kind=dict, check_tokens=None):
        return Completion(self.complete_json(messages, validate), None)

    def complete_json(self, messages, validate):
        payload = json.loads(messages[-1]["content"])
        self.payloads.append(payload)
        try:
            reply = self.responder(payload)
            if isinstance(reply, Exception):
                raise reply
            self.stats.calls += 1
            return parse_reply(reply, validate)
        except LLMError:
            self.stats.failures += 1
            raise


def verdict(misleading, severity="high", reason="because"):
    return json.dumps({"misleading": misleading, "severity": severity, "reason": reason})


class ScriptedJudgeClient:
    """Stand-in for the client as the conversation judges use it: `complete` with the prompt
    as one user message. `responder(prompt)` returns the raw reply text or an exception;
    `tokens(prompt)` the prompt token count the 'server' reports (None: not reported)."""

    def __init__(self, responder, tokens=None, model="fake-model", endpoint_type="local"):
        self.responder = responder
        self.tokens = tokens or (lambda prompt: max(1, len(prompt) // 4))
        self.model = model
        self.endpoint_type = endpoint_type
        self.stats = LLMStats()
        self.prompts = []

    def complete(self, messages, validate, *, kind=dict, check_tokens=None):
        (message,) = messages
        prompt = message["content"]
        self.prompts.append(prompt)
        try:
            raw = self.responder(prompt)
            if isinstance(raw, Exception):
                raise raw
            self.stats.calls += 1
            used = self.tokens(prompt)
            if check_tokens is not None:
                if used is None:
                    self.stats.usage_unreported += 1
                else:
                    check_tokens(used)
            return Completion(parse_reply(raw, validate, kind), used)
        except LLMError as exc:
            self.stats.count_failure(exc.reason)
            raise

    def complete_json(self, messages, validate):
        return self.complete(messages, validate).value


def entries(*rows):
    """A reply: rows are (turn_id, rating) or (turn_id, rating, failure_modes)."""
    out = []
    for row in rows:
        tid, rating, *modes = row
        entry = {"turn_id": tid, "explanation": f"because {tid}", "rating": rating}
        if modes:
            entry["failure_modes"] = modes[0]
        out.append(entry)
    return json.dumps(out)


class CompareFake:
    """One fake for everything `compare --judge` asks of a client: the conversation judges
    (a single user message: `judge(prompt)` returns the raw reply) and the fact check of a pair
    (system and user message: `guard(payload)` gets {"question", "before", "after"}). Either
    may return an exception instead of a reply."""

    def __init__(self, judge=None, guard=None, model="fake-model", endpoint_type="local"):
        self.judge = judge
        self.guard = guard
        self.model = model
        self.endpoint_type = endpoint_type
        self.stats = LLMStats()
        self.prompts = []
        self.payloads = []

    def complete(self, messages, validate, *, kind=dict, check_tokens=None):
        try:
            if len(messages) == 1:
                prompt = messages[0]["content"]
                self.prompts.append(prompt)
                raw = self.judge(prompt)
            else:
                payload = json.loads(messages[-1]["content"])
                self.payloads.append(payload)
                raw = self.guard(payload)
            if isinstance(raw, Exception):
                raise raw
            self.stats.calls += 1
            used = max(1, len(messages[-1]["content"]) // 4)
            if check_tokens is not None:
                check_tokens(used)
            return Completion(parse_reply(raw, validate, kind), used)
        except LLMError as exc:
            self.stats.count_failure(exc.reason)
            raise

    def complete_json(self, messages, validate):
        return self.complete(messages, validate).value


def finding(change, fact, before="", after=""):
    """One entry of a fact-check reply: the change, a few words, and the exact quotes."""
    return {"change": change, "fact": fact, "before_quote": before, "after_quote": after}


def fact_check(*findings, preserved=None, reason="because"):
    """A fact-check reply. `preserved` defaults to "no findings"."""
    return json.dumps(
        {
            "facts_preserved": (not findings) if preserved is None else preserved,
            "findings": list(findings),
            "reason": reason,
        }
    )


class AnswerFake:
    """Stand-in for the client as `replay` uses it: `complete_text(messages)` with the whole
    chat. `responder(messages)` returns the answer text or an exception; every call is kept in
    `calls`. Cached replies are marked by `cached(messages)`."""

    def __init__(self, responder, model="fake-answerer", endpoint_type="local", cached=None):
        self.responder = responder
        self.model = model
        self.endpoint_type = endpoint_type
        self.stats = LLMStats()
        self.calls = []
        self._cached = cached or (lambda messages: False)

    def complete_text(self, messages, *, check_tokens=None):
        self.calls.append([dict(m) for m in messages])
        try:
            raw = self.responder(messages)
            if isinstance(raw, Exception):
                raise raw
            self.stats.calls += 1
            if check_tokens is not None:
                check_tokens(max(1, sum(len(m["content"]) for m in messages) // 4))
            return Completion(raw, None, cached=self._cached(messages))
        except LLMError as exc:
            self.stats.count_failure(exc.reason)
            raise
