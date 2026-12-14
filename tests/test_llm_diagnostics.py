"""Why calls fail, reasoning tags, array replies, and the prompt-truncation check."""

import json

import pytest

from speakability_eval import scoring
from speakability_eval.llm import (
    LLMConfig,
    LLMParseError,
    LLMTruncatedError,
    check_prompt_tokens,
    extract_json,
    extract_json_object,
)
from test_llm import MESSAGES, OK, Transport, client, reply, validate

# --- reasoning tags -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        'The user wants JSON.\n</think>\n{"ok": true}',
        'step one {"ok": false} step two\n</think>\n\n{"ok": true}',
        '</think>{"ok": true}',
        '  </THINK>\n```json\n{"ok": true}\n```',
        'reasoning</think>Sure! {"ok": true} Done.',
        '<think>first</think> more reasoning</think>{"ok": true}',
        'The answer is {"ok": true}\n</think>',  # the closing tag after the answer
    ],
)
def test_a_closing_think_tag_without_an_opening_one_is_tolerated(raw):
    assert extract_json_object(raw) == OK


def test_a_closing_tag_inside_the_answer_does_not_hide_it():
    raw = '{"ok": true, "note": "mentions </think> literally"}'
    assert extract_json_object(raw)["ok"] is True


@pytest.mark.parametrize(
    "raw", ["only reasoning</think>", "reasoning</think>\nno json", "</think>"]
)
def test_a_closing_tag_with_nothing_after_it_is_a_parse_error(raw):
    with pytest.raises(LLMParseError):
        extract_json_object(raw)


def test_lone_closing_tag_through_the_client(tmp_path):
    c, _ = client(tmp_path, reply('hmm, let me think.\n</think>\n{"ok": true}'))
    assert c.complete_json(MESSAGES, validate) == OK


# --- arrays ---------------------------------------------------------------------------------

ROWS = [{"turn_id": 0, "rating": 1}, {"turn_id": 1, "rating": 0}]


@pytest.mark.parametrize(
    "raw",
    [
        json.dumps(ROWS),
        "```json\n" + json.dumps(ROWS, indent=1) + "\n```",
        "<think>draft [1, 2] and [{'a': 1}]</think>" + json.dumps(ROWS),
        "Here are the ratings:\n" + json.dumps(ROWS) + "\nHope that helps.",
        "reasoning\n</think>\n" + json.dumps(ROWS),
        json.dumps({"turns": ROWS}),
    ],
)
def test_an_array_of_objects_is_found(raw):
    assert extract_json(raw, list) == ROWS


def test_one_object_counts_as_an_array_of_one():
    assert extract_json('{"turn_id": 0, "rating": 1}', list) == [{"turn_id": 0, "rating": 1}]


@pytest.mark.parametrize("raw", ["", "[1, 2, 3]", "[]", "no json", "<think>[{}"])
def test_no_array_of_objects_raises(raw):
    with pytest.raises(LLMParseError):
        extract_json(raw, list)


def test_an_array_reply_through_the_client(tmp_path):
    c, _ = client(tmp_path, reply(json.dumps(ROWS)))
    done = c.complete(MESSAGES, lambda rows: rows, kind=list)
    assert done.value == ROWS and not done.cached


# --- why calls fail -----------------------------------------------------------------------------


def failing(tmp_path, *script, **cfg):
    c, t = client(tmp_path, *script, retries=0, cache=False, **cfg)
    with pytest.raises(Exception):  # noqa: B017 - each case raises an LLMError subclass
        c.complete_json(MESSAGES, validate)
    return c


@pytest.mark.parametrize(
    ("script", "reason"),
    [
        ((TimeoutError("slow"),), "timeout"),
        ((ConnectionRefusedError(),), "connection_error"),
        ((OSError("network unreachable"),), "connection_error"),
        (((500, ""),), "http_500"),
        (((404, ""),), "http_404"),
        (((401, ""),), "http_401"),
        (((429, ""),), "http_429"),
        ((reply('{"ok": false}'),), "parse_error"),
        ((reply("no json at all"),), "parse_error"),
        (((200, "not json"),), "bad_response"),
        ((reply(""),), "empty_reply"),
    ],
)
def test_each_failure_is_counted_under_its_reason(tmp_path, script, reason):
    c = failing(tmp_path, *script)
    assert c.stats.failure_reasons == {reason: 1}
    assert c.stats.failures == 1


def test_a_url_error_wrapping_a_timeout_counts_as_a_timeout(tmp_path):
    import urllib.error

    c = failing(tmp_path, urllib.error.URLError(TimeoutError("timed out")))
    assert c.stats.failure_reasons == {"timeout": 1}


def test_reasons_add_up_to_failures_and_count_refused_calls(tmp_path):
    c, _ = client(tmp_path, (503, ""), retries=0, cache=False, max_calls=4)
    for _ in range(6):
        with pytest.raises(Exception):  # noqa: B017
            c.complete_json(MESSAGES, validate)
    assert sum(c.stats.failure_reasons.values()) == c.stats.failures == 6
    # three failed calls in a row mark the endpoint down; the rest are refused unsent
    assert c.stats.failure_reasons == {"http_503": 3, "endpoint_down": 3}
    c2, _ = client(tmp_path, reply(), cache=False, max_calls=1)
    c2.complete_json(MESSAGES, validate)
    with pytest.raises(Exception):  # noqa: B017
        c2.complete_json(MESSAGES, validate)
    assert c2.stats.failure_reasons == {"over_cap": 1}


def test_the_final_reason_is_counted_once_not_every_retry(tmp_path):
    c, t = client(tmp_path, (500, ""), (500, ""), (429, ""), retries=2, cache=False)
    with pytest.raises(Exception):  # noqa: B017
        c.complete_json(MESSAGES, validate)
    assert len(t.requests) == 3 and c.stats.failure_reasons == {"http_429": 1}


def test_a_success_adds_no_reason(tmp_path):
    c, _ = client(tmp_path, cache=False)
    c.complete_json(MESSAGES, validate)
    assert c.stats.failure_reasons == {} and c.stats.failures == 0


def test_the_reasons_reach_the_report_json(tmp_path):
    c, _ = client(tmp_path, TimeoutError(), retries=0, cache=False)
    with pytest.raises(Exception):  # noqa: B017
        c.complete_json(MESSAGES, validate)
    from speakability_eval.llm import client_report

    assert client_report(c)["failure_reasons"] == {"timeout": 1}
    json.dumps(client_report(c))


# --- prompt tokens ------------------------------------------------------------------------------


def reply_with_usage(tokens, content='{"ok": true}'):
    body = {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": tokens}}
    return 200, json.dumps(body)


def test_prompt_tokens_are_read_from_usage(tmp_path):
    c, _ = client(tmp_path, reply_with_usage(321))
    done = c.complete(MESSAGES, validate)
    assert done.prompt_tokens == 321


@pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": "9"}, {"prompt_tokens": True}])
def test_missing_or_odd_usage_is_none(tmp_path, usage):
    body = {"choices": [{"message": {"content": '{"ok": true}'}}]}
    if usage is not None:
        body["usage"] = usage
    c, _ = client(tmp_path, (200, json.dumps(body)))
    assert c.complete(MESSAGES, validate).prompt_tokens is None


def test_check_prompt_tokens_fill_and_shortfall():
    check_prompt_tokens(2000, 8000, 4096)  # about 2000 expected, 2000 counted, room to spare
    with pytest.raises(LLMTruncatedError, match="context"):
        check_prompt_tokens(4096, 8000, 4096)  # the window is full
    with pytest.raises(LLMTruncatedError, match="probably cut"):
        check_prompt_tokens(1000, 20000, 32768)  # about 5000 expected, 1000 counted
    check_prompt_tokens(30, 100, 4096)  # tiny prompts are not judged by the estimate
    check_prompt_tokens(5000, 100, 0)  # a window of 0 means unknown: no fill check


def test_a_truncated_prompt_fails_with_its_own_reason_and_is_not_cached(tmp_path):
    ctx = 4096
    c, t = client(tmp_path, reply_with_usage(ctx))
    check = lambda n: check_prompt_tokens(n, 4000, ctx)  # noqa: E731
    with pytest.raises(LLMTruncatedError):
        c.complete(MESSAGES, validate, check_tokens=check)
    assert c.stats.failure_reasons == {"prompt_truncated": 1} and c.stats.calls == 1
    # nothing was cached: the next call asks again (and now the server reports a fitting size)
    t.script[:] = [reply_with_usage(1200)]
    done = c.complete(MESSAGES, validate, check_tokens=check)
    assert done.value == OK and len(t.requests) == 2


def test_a_cached_reply_that_fails_the_check_is_asked_for_again(tmp_path):
    c, t = client(tmp_path, reply_with_usage(1250))
    c.complete(MESSAGES, validate)  # cached with its token count
    c2, t2 = client(tmp_path, reply_with_usage(1000))
    done = c2.complete(
        MESSAGES, validate, check_tokens=lambda n: check_prompt_tokens(n, 4000, 1300)
    )
    assert done.value == OK and not done.cached and len(t2.requests) == 1
    # with a window that fits, the (new) cached reply is used
    c3, t3 = client(tmp_path, reply_with_usage(1000))
    done = c3.complete(
        MESSAGES, validate, check_tokens=lambda n: check_prompt_tokens(n, 4000, 8000)
    )
    assert done.cached and t3.requests == [] and done.prompt_tokens == 1000


def test_the_cache_keeps_the_token_count_and_nothing_else(tmp_path):
    c, _ = client(tmp_path, reply_with_usage(777))
    c.complete(MESSAGES, validate)
    (path,) = (tmp_path / "cache").rglob("*.json")
    assert json.loads(path.read_text()) == {"content": '{"ok": true}', "prompt_tokens": 777}


def test_missing_usage_is_counted_when_a_check_was_asked_for(tmp_path):
    c, _ = client(tmp_path, reply())
    c.complete(MESSAGES, validate, check_tokens=lambda n: None)
    assert c.stats.usage_unreported == 1
    c2, _ = client(tmp_path, reply())  # served from the cache, still no count
    c2.complete(MESSAGES, validate, check_tokens=lambda n: None)
    assert c2.stats.usage_unreported == 1 and c2.stats.cache_hits == 1


def test_defaults_for_the_context_window():
    assert LLMConfig().context_tokens == scoring.DEFAULT_LLM_CONTEXT_TOKENS == 4096
    assert Transport  # the shared scripted transport stays importable
