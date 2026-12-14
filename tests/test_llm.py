import json
from pathlib import Path

import pytest

from speakability_eval import llm, scoring
from speakability_eval.llm import (
    HttpRequest,
    LLMCapError,
    LLMConfig,
    LLMError,
    LLMParseError,
    LLMSetupError,
    LLMUnavailable,
    OpenAICompatClient,
    endpoint_type,
    extract_json_object,
    redact,
)

OK = {"ok": True}
SECRET = "sk-test-0123456789abcdef-not-a-real-key"


def validate(obj):
    if obj.get("ok") is not True:
        raise ValueError("ok must be true")
    return obj


def reply(content='{"ok": true}'):
    return 200, json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}]})


class Transport:
    """Plays back (status, body) pairs or exceptions and records every request."""

    def __init__(self, *script):
        self.script = list(script)
        self.requests: list[HttpRequest] = []

    def __call__(self, request):
        self.requests.append(request)
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        return item

    @property
    def bodies(self):
        return [json.loads(r.body) for r in self.requests]


MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "hello"}]


def client(tmp_path, *script, sleeps=None, cache=True, allow_remote=False, env=None, **cfg):
    cfg.setdefault("cache_dir", str(tmp_path / "cache") if cache else "")
    transport = Transport(*(script or (reply(),)))
    slept = sleeps if sleeps is not None else []
    c = OpenAICompatClient(
        LLMConfig(**cfg),
        allow_remote=allow_remote,
        env=env or {},
        transport=transport,
        sleep=slept.append,
    )
    return c, transport


# --- endpoints and consent ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "kind"),
    [
        ("http://localhost:11434/v1", "local"),
        ("http://LOCALHOST:11434/v1", "local"),
        ("http://127.0.0.1:8000/v1", "local"),
        ("http://127.1.2.3/v1", "local"),
        ("http://[::1]:11434/v1", "local"),
        ("http://ollama.localhost/v1", "local"),
        ("https://api.example.com/v1", "remote"),
        ("http://192.168.1.20:11434/v1", "remote"),
        ("http://0.0.0.0:11434/v1", "remote"),
        ("http://localhost.example.com/v1", "remote"),
        ("http://host.docker.internal:11434/v1", "remote"),
    ],
)
def test_endpoint_type(url, kind):
    assert endpoint_type(url) == kind


@pytest.mark.parametrize(
    "url",
    ["ftp://localhost/v1", "file:///etc/passwd", "localhost:11434", "http://", "http://u:p@h/v1"],
)
def test_bad_base_urls_are_refused(url):
    with pytest.raises(LLMSetupError):
        endpoint_type(url)


def test_defaults_are_a_local_ollama_with_a_non_thinking_qwen():
    c = LLMConfig()
    assert (c.base_url, c.model) == ("http://localhost:11434/v1", "qwen3:4b-instruct")
    assert c.reasoning_effort == "none" and c.api_key_env is None


def test_remote_endpoint_needs_allow_remote(tmp_path):
    with pytest.raises(LLMSetupError, match="--allow-remote"):
        client(tmp_path, base_url="https://api.example.com/v1")
    c, _ = client(tmp_path, base_url="https://api.example.com/v1", allow_remote=True)
    assert c.endpoint_type == "remote"


def test_local_endpoint_needs_no_flag(tmp_path):
    c, _ = client(tmp_path)
    assert c.endpoint_type == "local" and c.model == "qwen3:4b-instruct"


# --- API key ------------------------------------------------------------------------------


def test_key_comes_from_the_named_variable_and_goes_in_the_header_only(tmp_path):
    c, t = client(
        tmp_path,
        base_url="https://api.example.com/v1",
        api_key_env="MY_KEY",
        allow_remote=True,
        env={"MY_KEY": SECRET},
    )
    c.complete_json(MESSAGES, validate)
    assert t.requests[0].headers["Authorization"] == f"Bearer {SECRET}"
    assert SECRET not in t.requests[0].body.decode()
    assert SECRET not in repr(c) and SECRET not in repr(t.requests[0])
    assert SECRET not in json.dumps(c.stats.as_dict())
    assert not list((tmp_path / "cache").rglob("*")) or all(
        SECRET not in p.read_text() for p in (tmp_path / "cache").rglob("*.json")
    )


def test_missing_key_variable_is_a_setup_error_naming_the_variable_only(tmp_path):
    with pytest.raises(LLMSetupError, match="MY_KEY"):
        client(tmp_path, api_key_env="MY_KEY", env={})


def test_no_key_no_authorization_header(tmp_path):
    c, t = client(tmp_path)
    c.complete_json(MESSAGES, validate)
    assert "Authorization" not in t.requests[0].headers


def test_key_is_not_sent_to_a_remote_endpoint_over_plain_http(tmp_path):
    with pytest.raises(LLMSetupError, match="https"):
        client(
            tmp_path,
            base_url="http://192.168.1.20:8000/v1",
            api_key_env="MY_KEY",
            allow_remote=True,
            env={"MY_KEY": SECRET},
        )


def test_errors_never_contain_the_key_or_a_response_body(tmp_path):
    body = f"bad key {SECRET}"
    c, _ = client(
        tmp_path,
        (401, body),
        base_url="https://api.example.com/v1",
        api_key_env="MY_KEY",
        allow_remote=True,
        env={"MY_KEY": SECRET},
    )
    with pytest.raises(LLMError) as exc:
        c.complete_json(MESSAGES, validate)
    assert SECRET not in str(exc.value) and "bad key" not in str(exc.value)


def test_env_files_are_never_read():
    source = (Path(llm.__file__)).read_text()
    assert "dotenv" not in source and "load_dotenv" not in source


# --- the request ----------------------------------------------------------------------------


def test_request_shape_defaults(tmp_path):
    c, t = client(tmp_path)
    c.complete_json(MESSAGES, validate)
    (req,) = t.requests
    assert req.url == "http://localhost:11434/v1/chat/completions"
    body = t.bodies[0]
    assert body["model"] == "qwen3:4b-instruct"
    assert body["temperature"] == 0
    assert body["reasoning_effort"] == "none"
    assert body["messages"] == MESSAGES
    assert body["stream"] is False
    assert req.local and req.timeout == scoring.DEFAULT_LLM_TIMEOUT_LOCAL_SECONDS


def test_reasoning_effort_is_configurable_and_can_be_omitted(tmp_path):
    c, t = client(tmp_path, reasoning_effort="low", cache=False)
    c.complete_json(MESSAGES, validate)
    assert t.bodies[0]["reasoning_effort"] == "low"
    c2, t2 = client(tmp_path, reasoning_effort="", cache=False)
    c2.complete_json(MESSAGES, validate)
    assert "reasoning_effort" not in t2.bodies[0]


def test_trailing_slash_in_base_url(tmp_path):
    c, t = client(tmp_path, base_url="http://localhost:1234/v1/")
    c.complete_json(MESSAGES, validate)
    assert t.requests[0].url == "http://localhost:1234/v1/chat/completions"


# --- redaction --------------------------------------------------------------------------------


def test_redact_removes_emails_phones_and_long_identifiers():
    text = (
        "Write to jo.smith+billing@example.co.uk or call +44 20 7946 0958, (555) 010-0199 or "
        "555-010-0199. Order ORD-2024-883771, ticket 4829301847, token a1b2c3d4e5f6a7b8c9d0."
    )
    out = redact(text)
    assert out.count("[email]") == 1 and out.count("[phone]") == 3
    assert out.count("[id]") == 3
    for leaked in ("jo.smith", "7946", "010-0199", "883771", "4829301847", "a1b2c3d4"):
        assert leaked not in out


def test_redact_keeps_ordinary_text():
    text = (
        "Yes, it costs $12.50 a month, 3 gigabytes, on 2026-05-01 or 05/01/2026 at 9:30. "
        "Version 2.4.1, room 4B, call us from 9 to 5, the 1990s, 24/7, 100%."
    )
    assert redact(text) == text


def test_remote_endpoint_gets_redacted_text_and_local_gets_the_original(tmp_path):
    msgs = [{"role": "user", "content": "mail me at a.b@example.com, order ORD-2024-883771"}]
    c, t = client(tmp_path, base_url="https://api.example.com/v1", allow_remote=True)
    c.complete_json(msgs, validate)
    sent = t.bodies[0]["messages"][0]["content"]
    assert sent == "mail me at [email], order [id]"
    local, lt = client(tmp_path, cache=False)
    local.complete_json(msgs, validate)
    assert lt.bodies[0]["messages"][0]["content"] == msgs[0]["content"]


# --- parsing replies ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        '{"ok": true}',
        '  \n{"ok": true}\n ',
        '```json\n{"ok": true}\n```',
        '```\n{"ok": true}\n```',
        '<think>\nThe user wants {"ok": false} maybe.\n</think>\n{"ok": true}',
        '<think>reasoning</think>\n```json\n{"ok": true}\n```\nHope that helps!',
        '<THINK>reasoning</THINK>{"ok": true}',
        'reasoning that lost its opening tag</think>{"ok": true}',
        'Here is my verdict: {"ok": true} Let me know.',
        'Example: {"ok": false}\nFinal: {"ok": true}',
        '<think>draft {"ok": false}</think>```json\n{"ok": true}\n```',
    ],
)
def test_json_is_found_around_thinking_and_fences(raw):
    assert extract_json_object(raw) == OK


@pytest.mark.parametrize(
    "raw",
    ["", "no json here", "[1, 2]", '<think>{"ok": true}', '{"ok": ', "<think>never closed"],
)
def test_unparsable_replies_raise(raw):
    with pytest.raises(LLMParseError):
        extract_json_object(raw)


def test_nested_objects_are_not_mistaken_for_the_answer():
    assert extract_json_object('x {"a": {"b": 1}, "ok": true}') == {"a": {"b": 1}, "ok": True}


def test_invalid_shape_is_a_parse_error_and_counted(tmp_path):
    c, t = client(tmp_path, reply('{"ok": false}'))
    with pytest.raises(LLMParseError):
        c.complete_json(MESSAGES, validate)
    assert c.stats.failures == 1 and c.stats.calls == 1
    assert len(t.requests) == 1  # a bad answer is not retried


def test_thinking_reply_through_the_client(tmp_path):
    c, _ = client(tmp_path, reply('<think>hm</think>\n```json\n{"ok": true}\n```'))
    assert c.complete_json(MESSAGES, validate) == OK


@pytest.mark.parametrize(
    "body", ["not json", "{}", '{"choices": []}', '{"choices": [{"message": {"content": null}}]}']
)
def test_odd_response_bodies_are_failures(tmp_path, body):
    c, _ = client(tmp_path, (200, body))
    with pytest.raises(LLMError):
        c.complete_json(MESSAGES, validate)
    assert c.stats.failures == 1


# --- retries, timeout, cap ----------------------------------------------------------------------


def test_retries_transient_failures_with_backoff(tmp_path):
    sleeps: list[float] = []
    c, t = client(tmp_path, (500, ""), (429, ""), reply(), sleeps=sleeps)
    assert c.complete_json(MESSAGES, validate) == OK
    assert len(t.requests) == 3 and c.stats.calls == 3 and c.stats.retries == 2
    assert sleeps == [0.5, 1.0]
    assert c.stats.failures == 0


def test_network_errors_and_timeouts_are_retried(tmp_path):
    c, t = client(tmp_path, TimeoutError("slow"), ConnectionRefusedError(), reply())
    assert c.complete_json(MESSAGES, validate) == OK
    assert c.stats.calls == 3


def test_gives_up_after_the_configured_retries(tmp_path):
    c, t = client(tmp_path, (503, ""), retries=1)
    with pytest.raises(LLMError, match="HTTP 503"):
        c.complete_json(MESSAGES, validate)
    assert len(t.requests) == 2 and c.stats.failures == 1


def test_client_errors_are_not_retried(tmp_path):
    c, t = client(tmp_path, (401, ""))
    with pytest.raises(LLMError, match="HTTP 401"):
        c.complete_json(MESSAGES, validate)
    assert len(t.requests) == 1


def test_timeout_is_passed_to_the_transport(tmp_path):
    c, t = client(tmp_path, timeout_seconds=7.5)
    c.complete_json(MESSAGES, validate)
    assert t.requests[0].timeout == 7.5


def test_the_default_timeout_is_longer_for_a_local_endpoint(tmp_path):
    assert scoring.DEFAULT_LLM_TIMEOUT_LOCAL_SECONDS == 300
    assert scoring.DEFAULT_LLM_TIMEOUT_LOCAL_SECONDS > scoring.DEFAULT_LLM_TIMEOUT_REMOTE_SECONDS
    local, t = client(tmp_path / "a", base_url="http://127.0.0.1:11434/v1")
    local.complete_json(MESSAGES, validate)
    assert t.requests[0].timeout == 300
    remote, t = client(tmp_path / "b", base_url="https://models.example.com/v1", allow_remote=True)
    remote.complete_json(MESSAGES, validate)
    assert t.requests[0].timeout == scoring.DEFAULT_LLM_TIMEOUT_REMOTE_SECONDS
    assert LLMConfig().timeout_seconds is None and LLMConfig().effective_timeout() == 300
    assert LLMConfig(timeout_seconds=900).effective_timeout() == 900


def test_call_cap_counts_requests_and_blocks_further_ones(tmp_path):
    c, t = client(tmp_path, cache=False, max_calls=2)
    c.complete_json(MESSAGES, validate)
    c.complete_json(MESSAGES, validate)
    with pytest.raises(LLMCapError):
        c.complete_json(MESSAGES, validate)
    assert len(t.requests) == 2
    assert c.stats.calls == 2 and c.stats.over_cap == 1 and c.stats.failures == 1


def test_retries_count_towards_the_cap(tmp_path):
    c, t = client(tmp_path, (500, ""), reply(), max_calls=1)
    with pytest.raises(LLMCapError):
        c.complete_json(MESSAGES, validate)
    assert len(t.requests) == 1


def test_cache_hits_do_not_use_the_cap(tmp_path):
    c, t = client(tmp_path, max_calls=1)
    for _ in range(5):
        c.complete_json(MESSAGES, validate)
    assert c.stats.calls == 1 and c.stats.cache_hits == 4 and c.stats.over_cap == 0


def test_endpoint_that_keeps_failing_is_not_asked_again(tmp_path):
    c, t = client(tmp_path, ConnectionRefusedError(), retries=0, cache=False)
    for _ in range(scoring.LLM_MAX_CONSECUTIVE_FAILURES):
        with pytest.raises(LLMError):
            c.complete_json(MESSAGES, validate)
    assert len(t.requests) == scoring.LLM_MAX_CONSECUTIVE_FAILURES
    with pytest.raises(LLMUnavailable):
        c.complete_json(MESSAGES, validate)
    assert len(t.requests) == scoring.LLM_MAX_CONSECUTIVE_FAILURES  # nothing more was sent
    assert c.stats.unavailable == 1


def test_a_success_resets_the_failure_streak(tmp_path):
    c, t = client(tmp_path, (500, ""), reply(), retries=0, cache=False)
    with pytest.raises(LLMError):
        c.complete_json(MESSAGES, validate)
    assert c.complete_json(MESSAGES, validate) == OK


def test_redirects_are_not_followed():
    handler = llm._NoRedirect()
    assert handler.redirect_request(None, None, 302, "Found", {}, "http://elsewhere/") is None


# --- cache -------------------------------------------------------------------------------------


def test_cache_serves_repeats_without_a_request(tmp_path):
    c, t = client(tmp_path)
    assert c.complete_json(MESSAGES, validate) == OK
    assert c.complete_json(MESSAGES, validate) == OK
    assert len(t.requests) == 1
    assert (c.stats.calls, c.stats.cache_hits) == (1, 1)
    # a new client on the same directory (a later run) hits the same entries
    c2, t2 = client(tmp_path)
    assert c2.complete_json(MESSAGES, validate) == OK
    assert t2.requests == [] and c2.stats.cache_hits == 1


def test_cache_key_depends_on_model_endpoint_effort_and_messages(tmp_path):
    c, t = client(tmp_path)
    c.complete_json(MESSAGES, validate)
    for other in (
        dict(model="llama3.2"),
        dict(reasoning_effort="low"),
        dict(base_url="http://localhost:9999/v1"),
    ):
        c2, t2 = client(tmp_path, **other)
        c2.complete_json(MESSAGES, validate)
        assert len(t2.requests) == 1, other
    c3, t3 = client(tmp_path)
    c3.complete_json([*MESSAGES, {"role": "user", "content": "more"}], validate)
    assert len(t3.requests) == 1


def test_cache_holds_no_key_and_no_prompt(tmp_path):
    c, _ = client(
        tmp_path,
        base_url="https://api.example.com/v1",
        api_key_env="MY_KEY",
        allow_remote=True,
        env={"MY_KEY": SECRET},
    )
    c.complete_json([{"role": "user", "content": "private question text"}], validate)
    files = list((tmp_path / "cache").rglob("*.json"))
    assert len(files) == 1
    text = files[0].read_text()
    assert SECRET not in text and "private question" not in text


def test_unparsable_replies_are_not_cached(tmp_path):
    c, t = client(tmp_path, reply("garbage"), reply())
    with pytest.raises(LLMParseError):
        c.complete_json(MESSAGES, validate)
    assert c.complete_json(MESSAGES, validate) == OK
    assert len(t.requests) == 2


def test_a_corrupt_cache_entry_is_a_miss(tmp_path):
    c, t = client(tmp_path)
    c.complete_json(MESSAGES, validate)
    for path in (tmp_path / "cache").rglob("*.json"):
        path.write_text("{not json")
    c2, t2 = client(tmp_path)
    assert c2.complete_json(MESSAGES, validate) == OK
    assert len(t2.requests) == 1 and c2.stats.cache_hits == 0


def test_empty_cache_dir_turns_the_cache_off(tmp_path):
    c, t = client(tmp_path, cache=False)
    c.complete_json(MESSAGES, validate)
    c.complete_json(MESSAGES, validate)
    assert len(t.requests) == 2 and c.stats.cache_hits == 0
    assert not (tmp_path / "cache").exists()


def test_default_cache_directory_is_git_ignored():
    ignore = (Path(__file__).parents[1] / ".gitignore").read_text().split()
    assert scoring.DEFAULT_LLM_CACHE_DIR + "/" in ignore


def test_the_network_guard_blocks_the_real_transport():
    request = HttpRequest("http://localhost:11434/v1/chat/completions", {}, b"{}", 1.0, True)
    with pytest.raises(RuntimeError, match="network access is disabled"):
        llm.urllib_transport(request)


# --- plain-text replies (used by `replay`) ---------------------------------------------------


def test_complete_text_returns_the_reply_as_text_without_thinking(tmp_path):
    c, t = client(tmp_path, reply("<think>hmm</think>Unplug it for 30 seconds."))
    done = c.complete_text(MESSAGES)
    assert done.value == "Unplug it for 30 seconds." and not done.cached
    assert t.bodies[0]["temperature"] == 0


def test_complete_text_is_cached_and_redacted_like_the_json_calls(tmp_path):
    c, t = client(tmp_path, reply("A plain answer."))
    c.complete_text(MESSAGES)
    again = c.complete_text(MESSAGES)
    assert again.cached and len(t.requests) == 1 and c.stats.cache_hits == 1
    remote, rt = client(tmp_path, reply("ok"), allow_remote=True, base_url="https://example.com/v1")
    remote.complete_text([{"role": "user", "content": "mail me at ann@example.org"}])
    assert "ann@example.org" not in rt.requests[0].body.decode()
    assert "[email]" in rt.requests[0].body.decode()


def test_complete_text_counts_an_empty_answer_as_a_failure(tmp_path):
    c, _ = client(tmp_path, reply("<think>only thinking</think>"), cache=False)
    with pytest.raises(LLMError) as err:
        c.complete_text(MESSAGES)
    assert err.value.reason == "empty_reply" and c.stats.failure_reasons == {"empty_reply": 1}


def test_complete_text_runs_the_prompt_check(tmp_path):
    body = (
        200,
        json.dumps(
            {
                "choices": [{"message": {"content": "answer"}}],
                "usage": {"prompt_tokens": 4000},
            }
        ),
    )
    c, _ = client(tmp_path, body)
    with pytest.raises(llm.LLMTruncatedError):
        c.complete_text(
            MESSAGES, check_tokens=lambda n: llm.check_prompt_tokens(n, 100, context_tokens=4096)
        )
    assert c.stats.failure_reasons == {"prompt_truncated": 1}
