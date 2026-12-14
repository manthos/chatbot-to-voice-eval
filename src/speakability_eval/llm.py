"""One client for OpenAI-compatible chat endpoints (local Ollama by default).

Used only by `speakeval run --judge`; nothing else in the tool talks to a model. The client:

- sends temperature 0 and a configurable `reasoning_effort` (default "none");
- refuses a non-local endpoint unless the caller passes `allow_remote`, and then redacts
  emails, phone numbers and long identifiers from every message before sending;
- reads the API key from the environment variable named in the config, at start-up, and
  never prints, stores or caches it (it does not read `.env` files; export the variable);
- retries network errors, 429 and 5xx with a doubling pause, never follows redirects, and
  stops asking an endpoint that failed several times in a row;
- caps the requests sent per run and caches validated replies on disk, so a repeated run
  costs nothing;
- accepts replies with thinking blocks and code fences around the JSON.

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
from typing import Any, Protocol, TypeVar
from urllib.parse import urlsplit

from . import scoring

T = TypeVar("T")
Messages = Sequence[Mapping[str, str]]
CACHE_VERSION = 1


class LLMError(Exception):
    """A call that did not produce a usable reply. Messages never contain keys or bodies."""


class LLMSetupError(LLMError):
    """The client cannot be built as configured (bad URL, remote without consent, no key)."""


class LLMParseError(LLMError):
    """The model answered, but not with the JSON that was asked for."""


class LLMCapError(LLMError):
    """The per-run call cap was reached; nothing was sent."""


class LLMUnavailable(LLMError):
    """The endpoint failed several times in a row; nothing was sent."""


# --- configuration -------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMConfig:
    base_url: str = scoring.DEFAULT_LLM_BASE_URL
    model: str = scoring.DEFAULT_LLM_MODEL
    api_key_env: str | None = None  # the *name* of an environment variable; never the key
    reasoning_effort: str = scoring.DEFAULT_LLM_REASONING_EFFORT  # "" omits the parameter
    timeout_seconds: float = scoring.DEFAULT_LLM_TIMEOUT_SECONDS
    retries: int = scoring.DEFAULT_LLM_RETRIES
    max_calls: int = scoring.DEFAULT_LLM_MAX_CALLS
    cache_dir: str = scoring.DEFAULT_LLM_CACHE_DIR  # "" turns the cache off

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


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


def _redact_phone(m: re.Match[str]) -> str:
    digits = sum(c.isdigit() for c in m.group())
    if scoring.REDACT_PHONE_MIN_DIGITS <= digits <= scoring.REDACT_PHONE_MAX_DIGITS:
        return "[phone]"
    return m.group()


def _redact_token(m: re.Match[str]) -> str:
    tok = m.group()
    if _DATE_TOKEN.fullmatch(tok):
        return tok
    if tok.isdigit():
        return "[id]" if len(tok) >= scoring.REDACT_DIGITS_MIN else tok
    if len(tok) >= scoring.REDACT_ID_MIN_CHARS and any(c.isdigit() for c in tok):
        return "[id]"
    return tok


def redact(text: str) -> str:
    """Replace emails, phone numbers and long identifiers with placeholders.

    Heuristic and English-centric: it errs towards removing too much, and it can miss
    unusual formats. It is applied only when the endpoint is not local.
    """
    text = _EMAIL.sub("[email]", text)
    text = _PHONE.sub(_redact_phone, text)
    return _TOKEN.sub(_redact_token, text)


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


def extract_json_object(text: str) -> dict[str, Any]:
    """The JSON object in a model reply, ignoring thinking blocks, code fences and chatter.

    When a reply holds several objects the last one wins: examples come first, the answer
    last. Raises LLMParseError when there is none."""
    text = strip_reasoning(text).strip()
    candidates = [text, *(m.group(1).strip() for m in _FENCE.finditer(text))]
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    decoder = json.JSONDecoder()
    found: dict[str, Any] | None = None
    i = 0
    while (i := text.find("{", i)) != -1:
        try:
            obj, end = decoder.raw_decode(text, i)
        except ValueError:
            i += 1
            continue
        if isinstance(obj, dict):
            found = obj
        i = end
    if found is None:
        raise LLMParseError("the reply holds no JSON object")
    return found


def parse_reply(raw: str, validate: Callable[[dict[str, Any]], T]) -> T:
    """Parse a raw reply and validate it; `validate` raises ValueError for a bad shape."""
    obj = extract_json_object(raw)
    try:
        return validate(obj)
    except (ValueError, TypeError, KeyError) as exc:
        raise LLMParseError(f"the reply is not in the expected shape: {exc}") from exc


# --- statistics, cache, transport ---------------------------------------------------------


@dataclass
class LLMStats:
    calls: int = 0  # requests sent, retries included
    cache_hits: int = 0
    failures: int = 0  # complete_json calls that raised
    retries: int = 0
    over_cap: int = 0  # complete_json calls refused because the cap was reached
    unavailable: int = 0  # refused because the endpoint was marked down

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


class DiskCache:
    """Replies keyed by a hash of the request, one small JSON file each."""

    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)

    def _path(self, key: str) -> Path:
        return self.dir / key[:2] / f"{key}.json"

    def get(self, key: str) -> str | None:
        try:
            data = json.loads(self._path(key).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        content = data.get("content") if isinstance(data, dict) else None
        return content if isinstance(content, str) else None

    def put(self, key: str, content: str) -> None:
        path = self._path(key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"content": content}), encoding="utf-8")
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
        try:
            return self._complete_json(messages, validate)
        except LLMError:
            self.stats.failures += 1
            raise

    # -- internals -------------------------------------------------------------------------

    def _complete_json(self, messages: Messages, validate: Callable[[dict[str, Any]], T]) -> T:
        sent = [{"role": m["role"], "content": m["content"]} for m in messages]
        if self.endpoint_type == "remote":
            sent = [{**m, "content": redact(m["content"])} for m in sent]
        key = self._cache_key(sent)
        if self._cache is not None and (cached := self._cache.get(key)) is not None:
            try:
                value = parse_reply(cached, validate)
            except LLMParseError:
                pass  # an unusable cache entry is a miss
            else:
                self.stats.cache_hits += 1
                return value
        raw = self._request(sent)
        value = parse_reply(raw, validate)  # only replies that parse are cached
        if self._cache is not None:
            self._cache.put(key, raw)
        return value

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

    def _request(self, sent: Messages) -> str:
        if self._consecutive_failures >= scoring.LLM_MAX_CONSECUTIVE_FAILURES:
            self.stats.unavailable += 1
            raise LLMUnavailable(
                f"endpoint failed {self._consecutive_failures} calls in a row; not asking again"
            )
        request = HttpRequest(
            self._url,
            self._headers(),
            self._payload(sent),
            self.config.timeout_seconds,
            self.endpoint_type == "local",
        )
        attempts = 1 + max(0, self.config.retries)
        problem = "no attempt was made"
        for attempt in range(attempts):
            if self.stats.calls >= self.config.max_calls:
                self.stats.over_cap += 1
                raise LLMCapError(f"call cap of {self.config.max_calls} reached")
            self.stats.calls += 1
            try:
                status, body = self._transport(request)
            except (OSError, TimeoutError) as exc:
                problem = f"network error ({type(exc).__name__})"
            else:
                if status == 200:
                    self._consecutive_failures = 0
                    return self._content(body)
                problem = f"HTTP {status}"
                if not (status in (408, 425, 429) or status >= 500):
                    break  # 400, 401, 404 ...: asking again will not help
            if attempt + 1 < attempts:
                self.stats.retries += 1
                self._sleep(scoring.LLM_RETRY_BACKOFF_SECONDS * 2**attempt)
        self._consecutive_failures += 1
        raise LLMError(f"request failed: {problem}")

    def _content(self, body: str) -> str:
        try:
            content = json.loads(body)["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            self._consecutive_failures += 1
            raise LLMError("unexpected response shape") from exc
        if not isinstance(content, str) or not content.strip():
            self._consecutive_failures += 1
            raise LLMError("the reply was empty")
        return content


def make_client(config: LLMConfig, allow_remote: bool = False) -> OpenAICompatClient:
    """Build the real client. The CLI calls this; tests replace it with a fake."""
    return OpenAICompatClient(config, allow_remote=allow_remote)
