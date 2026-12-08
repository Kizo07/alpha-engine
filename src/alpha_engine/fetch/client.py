"""The one fetch client: throttle, fail-fast retry, endpoint circuit
breaker, wall-clock budget, landing -- for HTTP and yfinance alike.

Semantics (P0 LSE, now shared by every source; knobs in the spec's
``retry`` / ``rate_limit`` / ``budget_s``):

* only 429, 5xx and network errors are retried (429 honours
  ``Retry-After``); any other 4xx fails the request at once;
* one ``kill_on`` answer (410) disables the endpoint for the rest of the
  run, one ``kill_all_on`` answer (401/403) disables every endpoint;
  ``break_client`` consecutive client errors or ``break_transient``
  consecutive retry-exhausted failures do the same;
* ``not_found_ok``: a 404 is an expected miss -> ``None``, uncounted;
* spacing ``max(min_interval_s, 60/calls_per_min)`` between attempts;
* the budget stops further calls (:class:`Skip`), never a call in flight.

Every answer (errors included) goes to the landing zone, so a run can be
replayed offline (``ALPHA_ENGINE_FETCH_REPLAY``).
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from types import SimpleNamespace
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .. import __version__

logger = logging.getLogger("alpha_engine.fetch")

UA = {
    "default": f"alpha_engine/{__version__} research",
    "ext": "alpha-engine-ext/0.1 (research; polite fetch; contact: local user)",
    # SEC EDGAR requires a real contact; override with ALPHA_ENGINE_SEC_USER_AGENT
    "sec": "alpha-engine research tool; contact: local-operator@example.com",
    # Akamai tarpits unknown bot UAs on some hosts (fred.stlouisfed.org
    # stalls our UA on both HTTP stacks yet answers curl instantly)
    "curl": "curl/8.0",
    "browser": ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"),
}


SEC_UA_ENV = "ALPHA_ENGINE_SEC_USER_AGENT"
_SEC_UA_WARNED = False


def sec_user_agent() -> str:
    """SEC EDGAR User-Agent: ``$ALPHA_ENGINE_SEC_USER_AGENT`` (should name
    you and a contact email, per SEC fair-access rules), else a placeholder
    with a one-time warning."""
    global _SEC_UA_WARNED
    ua = os.environ.get(SEC_UA_ENV, "").strip()
    if ua:
        return ua
    if not _SEC_UA_WARNED:
        _SEC_UA_WARNED = True
        logger.warning("%s is unset; SEC EDGAR asks for a real contact in the "
                       "User-Agent (e.g. 'alpha_engine you@example.org')",
                       SEC_UA_ENV)
    return UA["sec"]


class Skip(RuntimeError):
    """Request not attempted: endpoint dead/disabled or budget exhausted."""


class HttpError(RuntimeError):
    def __init__(self, url: str, status: int | None, msg: str):
        super().__init__(msg)
        self.url = url
        self.status = status


def canon_url(url: str, params=None) -> str:
    parts = urlsplit(url)
    q = parse_qsl(parts.query, keep_blank_values=True)
    if params:
        items = params.items() if isinstance(params, dict) else params
        q += [(str(k), str(v)) for k, v in items if v is not None]
    return urlunsplit((parts.scheme, parts.netloc, parts.path,
                       urlencode(sorted(q)), ""))


def request_key(method: str, url: str, body: bytes = b"") -> str:
    h = hashlib.sha256(f"{method} {url}\n".encode() + (body or b""))
    return h.hexdigest()[:24]


@dataclass
class Reply:
    status: int
    content: bytes
    headers: dict = field(default_factory=dict)
    error: str | None = None      # network error (no status)


# ------------------------------------------------------------- run state
class Run:
    """Per-source run state: budget, throttle, breaker, accounting."""

    def __init__(self, source: str, budget_s: float = 0.0,
                 min_interval_s: float = 0.0, retry=None,
                 disabled=()) -> None:
        from .spec import Retry

        self.source = source
        self.budget_s = float(budget_s or 0)
        self.deadline = (time.monotonic() + self.budget_s
                         if self.budget_s > 0 else math.inf)
        self.min_interval_s = float(min_interval_s or 0)
        self.retry = retry or Retry()
        self.dead: dict[str, str] = {}
        self.all_dead: str | None = None
        self.disabled: set[str] = set(disabled or ())
        self._consec_client: dict[str, int] = {}
        self._consec_transient: dict[str, int] = {}
        self._last_call = 0.0
        self._lock = threading.Lock()
        self.calls = 0          # HTTP attempts
        self.ok = 0             # logical requests that succeeded
        self.failed = 0         # logical requests that failed
        self.budget_hit = False

    def remaining(self) -> float:
        return self.deadline - time.monotonic()

    def stop(self, endpoint: str) -> bool:
        if self.all_dead or endpoint in self.dead or endpoint in self.disabled:
            return True
        if self.remaining() <= 0:
            if not self.budget_hit:
                logger.error("%s: budget of %.0fs exhausted; stopping walk, "
                             "keeping partial results", self.source,
                             self.budget_s)
            self.budget_hit = True
            return True
        return False

    def why_stopped(self, endpoint: str) -> str:
        if endpoint in self.disabled:
            return "disabled by config"
        return self.all_dead or self.dead.get(endpoint) or "budget exhausted"

    def throttle(self, spacing: bool = True) -> None:
        """Space attempts (not when replaying from the landing zone)."""
        with self._lock:
            wait = self._last_call + self.min_interval_s - time.monotonic()
            if wait > 0 and spacing:
                time.sleep(wait)
            self._last_call = time.monotonic()
            self.calls += 1

    def record_ok(self, endpoint: str) -> None:
        with self._lock:
            self.ok += 1
            self._consec_client[endpoint] = 0
            self._consec_transient[endpoint] = 0

    def record_fail(self, endpoint: str, status: int | None,
                    transient: bool) -> None:
        r = self.retry
        with self._lock:
            self.failed += 1
            if status in r.kill_on or status in r.kill_all_on:
                why = f"HTTP {status}"
                if status in r.kill_all_on:
                    self.all_dead = why
                else:
                    self.dead[endpoint] = why
                logger.error("%s: %s on %s -> endpoint disabled for the rest "
                             "of this run", self.source, why, endpoint)
                return
            bucket = self._consec_transient if transient \
                else self._consec_client
            bucket[endpoint] = bucket.get(endpoint, 0) + 1
            limit = r.break_transient if transient else r.break_client
            if limit and bucket[endpoint] >= limit:
                self.dead[endpoint] = f"{bucket[endpoint]} consecutive failures"
                logger.error("%s: %s on %s -> endpoint disabled for the rest "
                             "of this run", self.source, self.dead[endpoint],
                             endpoint)

    def dead_map(self) -> dict[str, str]:
        dead = dict(self.dead)
        if self.all_dead:
            dead["*"] = self.all_dead
        return dead

    def summary(self) -> str:
        return (f"calls={self.calls} ok={self.ok} failed={self.failed} "
                f"dead={self.dead_map() or '{}'} budget_hit={self.budget_hit}")


# ------------------------------------------------------------- transports
def _send_requests(session, method, url, headers, body, timeout) -> Reply:
    r = session.request(method, url, headers=headers, data=body or None,
                        timeout=timeout)
    return Reply(r.status_code, r.content, dict(r.headers))


def _send_urllib(method, url, headers, body, timeout) -> Reply:
    req = urllib.request.Request(url, data=body or None, headers=headers,
                                 method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout[1]) as resp:
            return Reply(getattr(resp, "status", 200) or 200, resp.read(), {})
    except urllib.error.HTTPError as e:
        return Reply(e.code, b"", dict(e.headers or {}))


def _yf_call(ticker: str, call: str, args: dict) -> Reply:
    """Live yfinance call, serialised like an HTTP payload (frames as
    parquet bytes, objects as JSON) so it can be landed and replayed."""
    import yfinance as yf

    t = yf.Ticker(ticker)
    if call == "history":
        obj = t.history(**args)
    elif call == "earnings_dates":
        obj = t.get_earnings_dates(**args)
    elif call == "info":
        try:
            obj = t.get_info()
        except Exception:  # older/fallback accessor
            obj = t.info
        obj = {k: v for k, v in (obj or {}).items()
               if isinstance(v, (str, int, float, bool, type(None)))}
    elif call == "fast_info":
        obj = {"last_price": float(t.fast_info.last_price)}
    else:
        raise ValueError(f"unknown yfinance call {call!r}")
    if obj is None:
        return Reply(204, b"", {"x-kind": "none"})
    if hasattr(obj, "to_parquet"):
        buf = io.BytesIO()
        obj.to_parquet(buf)
        return Reply(200, buf.getvalue(), {"x-kind": "frame"})
    return Reply(200, json.dumps(obj, default=str).encode(),
                 {"x-kind": "json"})


def decode_yf(reply: Reply):
    import pandas as pd

    kind = reply.headers.get("x-kind")
    if kind == "none":
        return None
    if kind == "frame":
        return pd.read_parquet(io.BytesIO(reply.content))
    return json.loads(reply.content)


# ------------------------------------------------------------- client
class Client:
    """Fetch client of one source run (thread-safe)."""

    def __init__(self, spec, run: Run, landing=None, replay=None,
                 secret_headers: dict | None = None) -> None:
        import requests

        self.spec = spec
        self.run = run
        self.landing = landing
        self.replay = replay
        self._secret = dict(secret_headers or {})
        self._session = requests.Session()
        ua = sec_user_agent() if spec.ua == "sec" else UA.get(spec.ua, spec.ua)
        self._headers = {"User-Agent": ua, **spec.headers}

    def close(self) -> None:
        self._session.close()

    # -- one logical request
    def _attempts(self, endpoint, key, desc, send):
        """Retry loop shared by HTTP and yfinance requests."""
        run, r = self.run, self.run.retry
        last: str = ""
        status: int | None = None
        reply: Reply | None = None
        for attempt in range(max(1, r.max_attempts)):
            if run.stop(endpoint):
                raise Skip(f"{desc} not called: {run.why_stopped(endpoint)}")
            run.throttle(spacing=self.replay is None)
            stack = "urllib" if (r.alternate_stack and attempt % 2) \
                else "requests"
            if self.replay is not None:
                reply = self.replay.get(key, desc)
            else:
                try:
                    reply = send(stack)
                except Exception as e:  # noqa: BLE001 - network: retry
                    reply = Reply(0, b"", {}, error=f"{type(e).__name__}: {e}")
                if self.landing is not None:
                    self.landing.put(key, desc, reply)
            status = reply.status or None
            if reply.error is None and 200 <= reply.status < 300:
                run.record_ok(endpoint)
                return reply
            if status == 404 and r.not_found_ok:
                run.record_ok(endpoint)
                return None
            if status is not None and status not in r.retry_on:
                logger.warning("%s: %s failed (HTTP %s, not retried)",
                               self.spec.id, desc, status)
                run.record_fail(endpoint, status, transient=False)
                raise HttpError(desc, status,
                                f"GET failed: {desc}: HTTP {status}")
            last = reply.error or f"HTTP {status}"
            logger.warning("%s: %s failed (attempt %d): %s", self.spec.id,
                           desc, attempt + 1, last[:150])
            if attempt + 1 < r.max_attempts and self.replay is None:
                time.sleep(max(0.0, min(self._wait(reply, attempt),
                                        run.remaining())))
        run.record_fail(endpoint, status, transient=True)
        raise HttpError(desc, status, f"GET failed: {desc}: {last}")

    def _wait(self, reply: Reply, attempt: int) -> float:
        r = self.run.retry
        if reply.status == 429:
            ra = (reply.headers or {}).get("Retry-After") or \
                (reply.headers or {}).get("retry-after", "")
            try:
                return min(float(ra), r.retry_after_cap_s)
            except (TypeError, ValueError):
                return min(5.0 * 2 ** attempt, r.retry_after_cap_s)
        return float(min(2 ** attempt, r.backoff_cap_s))

    def request(self, url: str, *, params: dict | None = None,
                method: str = "GET", json_body=None, endpoint: str | None = None,
                headers: dict | None = None) -> Reply | None:
        """One logical HTTP request; ``None`` for an expected 404."""
        full = canon_url(url, params) if params else url
        body = json.dumps(json_body).encode() if json_body is not None \
            else b""
        hdrs = {**self._headers, **(headers or {})}
        if json_body is not None:
            hdrs.setdefault("Content-Type", "application/json")
        send_hdrs = {**hdrs, **self._secret}
        if endpoint is None:
            endpoint = urlsplit(url).netloc
        timeout = tuple(self.spec.timeout_s)
        key = request_key(method, canon_url(full), body)
        desc = f"{method} {full}" if method != "GET" else full

        def send(stack):
            if stack == "urllib":
                return _send_urllib(method, full, send_hdrs, body, timeout)
            return _send_requests(self._session, method, full, send_hdrs,
                                  body, timeout)
        return self._attempts(endpoint, key, desc, send)

    def get_bytes(self, url: str, **kw) -> bytes | None:
        rep = self.request(url, **kw)
        return None if rep is None else rep.content

    def get_text(self, url: str, encoding: str = "utf-8",
                 errors: str = "replace", **kw) -> str | None:
        rep = self.request(url, **kw)
        return None if rep is None else rep.content.decode(encoding, errors)

    def get_json(self, url: str, **kw):
        rep = self.request(url, **kw)
        return None if rep is None else json.loads(rep.content)

    def yf(self, ticker: str, call: str, **args):
        """One yfinance call (frame, dict or None) through the engine."""
        args_s = json.dumps(args, sort_keys=True, default=str)
        desc = f"yfinance://{call}/{ticker}?{args_s}"
        key = request_key("YF", desc)
        rep = self._attempts("yfinance", key, desc,
                             lambda stack: _yf_call(ticker, call, args))
        out = decode_yf(rep) if rep is not None else None
        if call == "fast_info" and isinstance(out, dict):
            return SimpleNamespace(**out)
        return out
