"""One client for OpenAI-compatible chat endpoints (local Ollama by default).

Used by the `--judge` options, `guard-check` and `replay`; nothing else in the tool talks to a
model. The client:

- sends temperature 0 and a configurable `reasoning_effort` (default "none");
- refuses a non-local endpoint unless the caller passes `allow_remote`, and then redacts
  emails, phone numbers and long identifiers from every message before sending;
- reads the API key from the environment variable named in the config, at start-up, and
  never prints, stores or caches it (it does not read `.env` files; export the variable);
- retries network errors, 429 and 5xx with a doubling pause, never follows redirects, and
  stops asking an endpoint that failed several times in a row;
- caps the requests sent per run and caches validated replies on disk, so a repeated run
  costs nothing;
- accepts replies with thinking blocks (also a closing tag with no opening one) and code
  fences around the JSON, an object or an array;
- counts why calls failed (timeout, HTTP status, parse error ...) and, for callers that ask,
  checks the server's prompt token count against the context window.

The cache holds the model's replies, which may quote the answers that were judged: keep
the directory out of git (the default one is ignored) and out of shared folders.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Generic, Protocol, TypeVar
from urllib.parse import urlsplit

from . import scoring

T = TypeVar("T")
Messages = Sequence[Mapping[str, str]]
CACHE_VERSION = 1


class LLMError(Exception):
    """A call that did not produce a usable reply. Messages never contain keys or bodies.

    `reason` is a short category (timeout, connection_error, http_503, parse_error ...) that
    the run report counts."""

    reason = "error"

    def __init__(self, message: str = "", reason: str | None = None) -> None:
        super().__init__(message)
        if reason:
            self.reason = reason


class LLMSetupError(LLMError):
    """The client cannot be built as configured (bad URL, remote without consent, no key)."""


class LLMParseError(LLMError):
    """The model answered, but not with the JSON that was asked for."""

    reason = "parse_error"


class LLMCapError(LLMError):
    """The per-run call cap was reached; nothing was sent."""

    reason = "over_cap"


class LLMUnavailable(LLMError):
    """The endpoint failed several times in a row; nothing was sent."""

    reason = "endpoint_down"


class LLMTruncatedError(LLMError):
    """The server reports a prompt that fills (or is much shorter than) what was sent: the
    model's context window cut it, so the reply cannot be trusted."""

    reason = "prompt_truncated"


# --- configuration -------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMConfig:
    base_url: str = scoring.DEFAULT_LLM_BASE_URL
    model: str = scoring.DEFAULT_LLM_MODEL
    api_key_env: str | None = None  # the *name* of an environment variable; never the key
    reasoning_effort: str = scoring.DEFAULT_LLM_REASONING_EFFORT  # "" omits the parameter
    # Seconds to wait for one reply; None: 300 for a local endpoint (the model may need to load,
    # and a CPU reads a long prompt slowly), 120 for a remote one.
    timeout_seconds: float | None = None
    retries: int = scoring.DEFAULT_LLM_RETRIES
    max_calls: int = scoring.DEFAULT_LLM_MAX_CALLS
    cache_dir: str = scoring.DEFAULT_LLM_CACHE_DIR  # "" turns the cache off
    # The model's context window in tokens, as set on the server (Ollama: `num_ctx`). It sizes
    # the batches of the conversation judges and the check for a truncated prompt.
    context_tokens: int = scoring.DEFAULT_LLM_CONTEXT_TOKENS

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def effective_timeout(self) -> float:
        """The timeout in seconds: the configured one, else the default for the endpoint type."""
        if self.timeout_seconds is not None:
            return self.timeout_seconds
        if endpoint_type(self.base_url) == "local":
            return scoring.DEFAULT_LLM_TIMEOUT_LOCAL_SECONDS
        return scoring.DEFAULT_LLM_TIMEOUT_REMOTE_SECONDS


def endpoint_host(base_url: str) -> str:
    """The host of a base URL, after checking it is plain http(s) without credentials."""
    try:
        parts = urlsplit(base_url)
        host = parts.hostname
    except ValueError as exc:
        raise LLMSetupError(f"base_url is not a valid URL: {exc}") from exc
    if parts.scheme not in ("http", "https") or not host:
        raise LLMSetupError("base_url must be an http:// or https:// URL with a host")
    if parts.username or parts.password:
        raise LLMSetupError("base_url must not contain credentials; use api_key_env")
    return host


def endpoint_type(base_url: str) -> str:
    """ "local" for loopback hosts (localhost, 127.0.0.0/8, ::1), otherwise "remote"."""
    host = endpoint_host(base_url).lower().rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return "local"
    try:
        return "local" if ipaddress.ip_address(host).is_loopback else "remote"
    except ValueError:
        return "remote"


# --- redaction -----------------------------------------------------------------------------

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_PHONE = re.compile(
    r"(?<![\w.])(?:"
    r"\+\d[\d ().-]{5,}\d"  # international: +44 20 7946 0958
    r"|\(\d{2,4}\)[ .-]?\d[\d .-]{4,}\d"  # (555) 010-0199
    r"|\d{3}[ .-]\d{3}[ .-]\d{4}"  # 555-010-0199
    r"|0\d{2,4}[ .-]\d{3,4}[ .-]\d{3,4}"  # 020 7946 0958
    r"|\d{3}-\d{4}"  # 555-0199
    r")(?![\w-])"
)
_TOKEN = re.compile(r"(?<![\w-])[A-Za-z0-9][A-Za-z0-9_-]*(?![\w-])")
_DATE_TOKEN = re.compile(r"\d{4}-\d{2}-\d{2}(?:T\d{1,2})?")


def _redact_phone(m: re.Match[str], counts: dict[str, int] | None = None) -> str:
    digits = sum(c.isdigit() for c in m.group())
    if scoring.REDACT_PHONE_MIN_DIGITS <= digits <= scoring.REDACT_PHONE_MAX_DIGITS:
        if counts is not None:
            counts["phone"] += 1
        return "[phone]"
    return m.group()


def _redact_token(m: re.Match[str], counts: dict[str, int] | None = None) -> str:
    tok = m.group()
    if _DATE_TOKEN.fullmatch(tok):
        return tok
    if tok.isdigit():
        found = len(tok) >= scoring.REDACT_DIGITS_MIN
    else:
        found = len(tok) >= scoring.REDACT_ID_MIN_CHARS and any(c.isdigit() for c in tok)
    if not found:
        return tok
    if counts is not None:
        counts["id"] += 1
    return "[id]"


def redact_counted(text: str) -> tuple[str, dict[str, int]]:
    """`redact`, also returning how many emails, phone numbers and identifiers it replaced."""
    counts = {"email": 0, "phone": 0, "id": 0}

    def email(_: re.Match[str]) -> str:
        counts["email"] += 1
        return "[email]"

    text = _EMAIL.sub(email, text)
    text = _PHONE.sub(lambda m: _redact_phone(m, counts), text)
    text = _TOKEN.sub(lambda m: _redact_token(m, counts), text)
    return text, counts


def redact(text: str) -> str:
    """Replace emails, phone numbers and long identifiers with placeholders.

    Heuristic and English-centric: it errs towards removing too much, and it can miss
    unusual formats. It is applied only when the endpoint is not local.
    """
    return redact_counted(text)[0]


# --- reply parsing -------------------------------------------------------------------------

_THINK_BLOCK = re.compile(r"<(think|thinking|reasoning)>.*?</\1>", re.S | re.I)
_THINK_CLOSE = re.compile(r"</(?:think|thinking|reasoning)>", re.I)
_THINK_OPEN = re.compile(r"<(?:think|thinking|reasoning)>", re.I)
_FENCE = re.compile(r"```[A-Za-z0-9_-]*[ \t]*\n?(.*?)```", re.S)


def strip_reasoning(text: str) -> str:
    """Drop thinking blocks: closed ones, a lone closing tag (the opening was never sent),
    and an opening tag that was never closed (the reasoning ran out of tokens)."""
    text = _THINK_BLOCK.sub("", text)
    closes = list(_THINK_CLOSE.finditer(text))
    if closes:
        text = text[closes[-1].end() :]
    opened = _THINK_OPEN.search(text)
    if opened:
        text = text[: opened.start()]
    return text


def _fits(obj: Any, kind: type) -> bool:
    if kind is dict:
        return isinstance(obj, dict)
    return isinstance(obj, list) and bool(obj) and all(isinstance(x, dict) for x in obj)


def _json_values(text: str, kind: type) -> list[Any]:
    """Every JSON value of type `kind` (dict or list) in `text`, in order of appearance:
    the whole text, code fences, then any value embedded in chatter."""
    found: list[Any] = []
    for cand in [text, *(m.group(1).strip() for m in _FENCE.finditer(text))]:
        try:
            obj = json.loads(cand)
        except ValueError:
            continue
        if _fits(obj, kind):
            found.append(obj)
    if found:
        return found[:1]  # the whole reply (or a fence) is the answer
    opener = "{" if kind is dict else "["
    decoder = json.JSONDecoder()
    i = 0
    while (i := text.find(opener, i)) != -1:
        try:
            obj, end = decoder.raw_decode(text, i)
        except ValueError:
            i += 1
            continue
        if _fits(obj, kind):
            found.append(obj)
        i = end
    return found


def _search(text: str, kind: type) -> list[Any]:
    found = _json_values(text, kind)
    if not found and kind is list:  # one object where an array of one was asked for
        found = [[obj] for obj in _json_values(text, dict)]
    return found


def extract_json(text: str, kind: type = dict) -> Any:
    """The JSON object (`kind=dict`) or array of objects (`kind=list`; a lone object counts as
    an array of one) in a model reply, ignoring thinking blocks, code fences and chatter.

    When a reply holds several the last one wins: examples come first, the answer last.
    A closing thinking tag with no opening one hides everything before it; should that
    leave no JSON (the tag text was part of the answer), the text before it is searched
    too. Raises LLMParseError when there is none."""
    found = _search(strip_reasoning(text).strip(), kind)
    if not found and _THINK_CLOSE.search(text):
        found = _search(_THINK_OPEN.sub("", _THINK_CLOSE.sub("", text)).strip(), kind)
    if not found:
        name = "object" if kind is dict else "array"
        raise LLMParseError(f"the reply holds no JSON {name}")
    return found[-1]


def extract_json_object(text: str) -> dict[str, Any]:
    return extract_json(text, dict)


def parse_reply(raw: str, validate: Callable[[Any], T], kind: type = dict) -> T:
    """Parse a raw reply and validate it; `validate` raises ValueError for a bad shape."""
    obj = extract_json(raw, kind)
    try:
        return validate(obj)
    except (ValueError, TypeError, KeyError) as exc:
        raise LLMParseError(f"the reply is not in the expected shape: {exc}") from exc


# --- statistics, cache, transport ---------------------------------------------------------


@dataclass
class LLMStats:
    calls: int = 0  # requests sent, retries included
    cache_hits: int = 0
    failures: int = 0  # complete calls that raised
    retries: int = 0
    over_cap: int = 0  # complete calls refused because the cap was reached
    unavailable: int = 0  # refused because the endpoint was marked down
    # Why the failed calls failed: timeout, connection_error, http_<status>, parse_error,
    # empty_reply, bad_response, prompt_truncated, over_cap, endpoint_down. The counts add up
    # to `failures`.
    failure_reasons: dict[str, int] = field(default_factory=dict)
    usage_unreported: int = 0  # replies that carried no prompt token count

    def count_failure(self, reason: str) -> None:
        self.failures += 1
        self.failure_reasons[reason] = self.failure_reasons.get(reason, 0) + 1

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Completion(Generic[T]):
    """A validated reply with what the server said about the prompt."""

    value: T
    prompt_tokens: int | None  # the server's count; None when it did not report one
    cached: bool = False


def check_prompt_tokens(prompt_tokens: int, prompt_chars: int, context_tokens: int) -> None:
    """Raise LLMTruncatedError when the reported prompt size says the model did not see all
    of what was sent.

    Two signs: the prompt fills the context window (a server truncates to fit, and a prompt
    that nearly fills it leaves no room for the reply), or the server counted far fewer
    tokens than the text can hold (a truncated prompt is reported at its cut size). Both are
    heuristics: the second needs a long prompt to be reliable."""
    if context_tokens > 0 and prompt_tokens >= scoring.TRUNCATION_FILL_RATIO * context_tokens:
        raise LLMTruncatedError(
            f"the prompt used {prompt_tokens} of {context_tokens} context tokens; "
            "the model's context window is too small for it"
        )
    estimate = prompt_chars / scoring.CHARS_PER_TOKEN
    if (
        estimate >= scoring.TRUNCATION_MIN_ESTIMATE_TOKENS
        and prompt_tokens < scoring.TRUNCATION_SHORT_RATIO * estimate
    ):
        raise LLMTruncatedError(
            f"the server counted {prompt_tokens} prompt tokens for about {estimate:.0f} "
            "expected; the prompt was probably cut"
        )


def _token_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


class DiskCache:
    """Replies keyed by a hash of the request, one small JSON file each."""

    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)

    def _path(self, key: str) -> Path:
        return self.dir / key[:2] / f"{key}.json"

    def get(self, key: str) -> tuple[str, int | None] | None:
        """The cached reply and the prompt token count the server reported for it."""
        try:
            data = json.loads(self._path(key).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        content = data.get("content") if isinstance(data, dict) else None
        if not isinstance(content, str):
            return None
        return content, _token_count(data.get("prompt_tokens"))

    def put(self, key: str, content: str, prompt_tokens: int | None = None) -> None:
        path = self._path(key)
        entry: dict[str, Any] = {"content": content}
        if prompt_tokens is not None:
            entry["prompt_tokens"] = prompt_tokens
        try:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(entry), encoding="utf-8")
            tmp.chmod(0o600)
            tmp.replace(path)
        except OSError:
            pass  # a cache that cannot be written only costs repeat calls


@dataclass(frozen=True)
class HttpRequest:
    url: str
    headers: Mapping[str, str] = field(repr=False)  # holds the key; never printed
    body: bytes
    timeout: float
    local: bool


Transport = Callable[[HttpRequest], "tuple[int, str]"]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None  # a redirect could move local text to another host


def urllib_transport(req: HttpRequest) -> tuple[int, str]:
    """POST with urllib. Network failures raise OSError; HTTP errors return their status."""
    handlers: list[Any] = [_NoRedirect()]
    if req.local:
        handlers.append(urllib.request.ProxyHandler({}))  # local text never goes to a proxy
    opener = urllib.request.build_opener(*handlers)
    request = urllib.request.Request(req.url, data=req.body, headers=dict(req.headers))
    try:
        with opener.open(request, timeout=req.timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, ""  # the body of an error may echo credentials; drop it


# --- the client ---------------------------------------------------------------------------


class LLMClient(Protocol):
    """What the judge needs. Tests supply a fake with this shape."""

    model: str
    endpoint_type: str
    stats: LLMStats

    def complete_json(self, messages: Messages, validate: Callable[[dict[str, Any]], T]) -> T: ...

    def complete(
        self,
        messages: Messages,
        validate: Callable[[Any], T],
        *,
        kind: type = dict,
        check_tokens: Callable[[int], None] | None = None,
    ) -> Completion[T]: ...

    def complete_text(
        self, messages: Messages, *, check_tokens: Callable[[int], None] | None = None
    ) -> Completion[str]: ...


def text_reply(raw: str) -> str:
    """A free-text reply with any thinking block removed. Raises LLMError (empty_reply) when
    nothing is left."""
    text = strip_reasoning(raw).strip()
    if not text:
        raise LLMError("the reply held no text after the thinking block", "empty_reply")
    return text


def _is_timeout(exc: BaseException) -> bool:
    return isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError)


class OpenAICompatClient:
    """Chat-completions client for Ollama, vLLM, llama.cpp, OpenAI and similar servers."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        allow_remote: bool = False,
        env: Mapping[str, str] | None = None,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.model = config.model
        self.endpoint_type = endpoint_type(config.base_url)
        self.stats = LLMStats()
        self._transport = transport or urllib_transport
        self._sleep = sleep
        self._consecutive_failures = 0
        if not config.model.strip():
            raise LLMSetupError("llm.model must not be empty")
        if self.endpoint_type == "remote" and not allow_remote:
            raise LLMSetupError(
                f"{endpoint_host(config.base_url)} is not a local endpoint; pass --allow-remote "
                "to send (redacted) answers to it"
            )
        self._api_key: str | None = None
        if config.api_key_env:
            key = (os.environ if env is None else env).get(config.api_key_env)
            if not key:
                raise LLMSetupError(
                    f"environment variable {config.api_key_env} is not set "
                    "(it is named by llm.api_key_env)"
                )
            self._api_key = key
        if (
            self._api_key
            and self.endpoint_type == "remote"
            and urlsplit(config.base_url).scheme != "https"
        ):
            raise LLMSetupError("an API key is only sent to a remote endpoint over https")
        self._url = config.base_url.rstrip("/") + "/chat/completions"
        self._cache = DiskCache(config.cache_dir) if config.cache_dir else None

    def __repr__(self) -> str:
        return f"OpenAICompatClient(model={self.model!r}, endpoint_type={self.endpoint_type!r})"

    # -- public ----------------------------------------------------------------------------

    def complete_json(self, messages: Messages, validate: Callable[[dict[str, Any]], T]) -> T:
        return self.complete(messages, validate).value

    def complete(
        self,
        messages: Messages,
        validate: Callable[[Any], T],
        *,
        kind: type = dict,
        check_tokens: Callable[[int], None] | None = None,
    ) -> Completion[T]:
        """Ask once and return the validated reply (a JSON object, or with `kind=list` an
        array of objects). `check_tokens` gets the server's prompt token count and raises
        LLMTruncatedError when the prompt was cut; such a reply is never cached, and a cached
        reply whose count fails the check is asked for again."""
        return self._counted(messages, lambda raw: parse_reply(raw, validate, kind), check_tokens)

    def complete_text(
        self, messages: Messages, *, check_tokens: Callable[[int], None] | None = None
    ) -> Completion[str]:
        """Ask once and return the reply as plain text (thinking blocks removed). Same
        redaction, cache, retries, call cap and prompt check as `complete`."""
        return self._counted(messages, text_reply, check_tokens)

    def _counted(
        self,
        messages: Messages,
        parse: Callable[[str], T],
        check_tokens: Callable[[int], None] | None,
    ) -> Completion[T]:
        try:
            return self._complete(messages, parse, check_tokens)
        except LLMError as exc:
            self.stats.count_failure(exc.reason)
            raise

    # -- internals -------------------------------------------------------------------------

    def _complete(
        self,
        messages: Messages,
        parse: Callable[[str], T],
        check_tokens: Callable[[int], None] | None,
    ) -> Completion[T]:
        sent = [{"role": m["role"], "content": m["content"]} for m in messages]
        if self.endpoint_type == "remote":
            sent = [{**m, "content": redact(m["content"])} for m in sent]
        key = self._cache_key(sent)
        if self._cache is not None and (cached := self._cache.get(key)) is not None:
            raw, tokens = cached
            try:
                if check_tokens is not None and tokens is not None:
                    check_tokens(tokens)
                value = parse(raw)
            except LLMError:
                pass  # an unusable or truncated cache entry is a miss
            else:
                self.stats.cache_hits += 1
                if check_tokens is not None and tokens is None:
                    self.stats.usage_unreported += 1
                return Completion(value, tokens, cached=True)
        raw, tokens = self._request(sent)
        if check_tokens is not None:
            if tokens is None:
                self.stats.usage_unreported += 1
            else:
                check_tokens(tokens)  # raises for a truncated prompt; nothing is cached
        value = parse(raw)  # only replies that parse are cached
        if self._cache is not None:
            self._cache.put(key, raw, tokens)
        return Completion(value, tokens)

    def _cache_key(self, sent: Messages) -> str:
        material = {
            "v": CACHE_VERSION,
            "url": self._url,
            "model": self.model,
            "reasoning_effort": self.config.reasoning_effort,
            "temperature": scoring.LLM_TEMPERATURE,
            "messages": sent,
        }
        blob = json.dumps(material, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def _payload(self, sent: Messages) -> bytes:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(sent),
            "temperature": scoring.LLM_TEMPERATURE,
            "stream": False,
        }
        if self.config.reasoning_effort:
            payload["reasoning_effort"] = self.config.reasoning_effort
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "speakeval",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _request(self, sent: Messages) -> tuple[str, int | None]:
        if self._consecutive_failures >= scoring.LLM_MAX_CONSECUTIVE_FAILURES:
            self.stats.unavailable += 1
            raise LLMUnavailable(
                f"endpoint failed {self._consecutive_failures} calls in a row; not asking again"
            )
        request = HttpRequest(
            self._url,
            self._headers(),
            self._payload(sent),
            self.config.effective_timeout(),
            self.endpoint_type == "local",
        )
        attempts = 1 + max(0, self.config.retries)
        problem, reason = "no attempt was made", "error"
        for attempt in range(attempts):
            if self.stats.calls >= self.config.max_calls:
                self.stats.over_cap += 1
                raise LLMCapError(f"call cap of {self.config.max_calls} reached")
            self.stats.calls += 1
            try:
                status, body = self._transport(request)
            except (OSError, TimeoutError) as exc:
                reason = "timeout" if _is_timeout(exc) else "connection_error"
                problem = f"network error ({type(exc).__name__})"
            else:
                if status == 200:
                    self._consecutive_failures = 0
                    return self._content(body)
                problem, reason = f"HTTP {status}", f"http_{status}"
                if not (status in (408, 425, 429) or status >= 500):
                    break  # 400, 401, 404 ...: asking again will not help
            if attempt + 1 < attempts:
                self.stats.retries += 1
                self._sleep(scoring.LLM_RETRY_BACKOFF_SECONDS * 2**attempt)
        self._consecutive_failures += 1
        raise LLMError(f"request failed: {problem}", reason)

    def _content(self, body: str) -> tuple[str, int | None]:
        try:
            data = json.loads(body)
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            self._consecutive_failures += 1
            raise LLMError("unexpected response shape", "bad_response") from exc
        if not isinstance(content, str) or not content.strip():
            self._consecutive_failures += 1
            raise LLMError("the reply was empty", "empty_reply")
        usage = data.get("usage")
        tokens = _token_count(usage.get("prompt_tokens")) if isinstance(usage, dict) else None
        return content, tokens


def _client_timeout(client: LLMClient) -> float | None:
    config = getattr(client, "config", None)
    return config.effective_timeout() if isinstance(config, LLMConfig) else None


def client_report(client: LLMClient) -> dict[str, Any]:
    """What the run report says about the client: model, endpoint, call counts, why calls failed."""
    stats = client.stats
    return {
        "model": client.model,
        "endpoint_type": client.endpoint_type,
        "redaction": client.endpoint_type == "remote",
        "calls": stats.calls,
        "cache_hits": stats.cache_hits,
        "failures": stats.failures,
        "failure_reasons": dict(sorted(stats.failure_reasons.items())),
        "retries": stats.retries,
        "timeout_seconds": _client_timeout(client),
        "refused_over_cap": stats.over_cap,
        "refused_endpoint_down": stats.unavailable,
        "usage_unreported": stats.usage_unreported,
    }


def make_client(config: LLMConfig, allow_remote: bool = False) -> OpenAICompatClient:
    """Build the real client. The CLI calls this; tests replace it with a fake."""
    return OpenAICompatClient(config, allow_remote=allow_remote)
