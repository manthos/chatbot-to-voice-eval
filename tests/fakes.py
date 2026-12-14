"""A scripted stand-in for the LLM client: no sockets, no model."""

import json

from speakability_eval.llm import LLMError, LLMStats, parse_reply


class FakeClient:
    """Implements the `LLMClient` shape. `responder` gets the decoded user payload
    ({"question", "heard", "full_answer"}) and returns a raw reply or an exception."""

    def __init__(self, responder, model="fake-model", endpoint_type="local"):
        self.responder = responder
        self.model = model
        self.endpoint_type = endpoint_type
        self.stats = LLMStats()
        self.payloads = []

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
