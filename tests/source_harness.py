"""Offline harness for source parity: recorded payloads behind a fake
network (requests, urllib, yfinance), frozen clock, scratch data root.

Used by ``tests/test_source_parity.py`` and by
``tests/fixtures/sources/_record.py`` (which recorded ``expected/`` from
the pre-P4 fetchers). A scenario lives in
``tests/fixtures/sources/<name>/``::

    scenario.yaml   call (factors|ext|prices|universe), source, tickers,
                    cfg overrides, routes, yfinance fixtures, default reply
    payloads/       raw vendor responses served by the fake network
    seed/           files copied into the scratch data root first
    expected/       data-root files the legacy fetchers produced
                    (+ summary.json: the per-source ok flags)
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pandas as pd
import requests
import yaml

FIX = Path(__file__).resolve().parent / "fixtures" / "sources"
FROZEN = "2026-11-17 23:30:00+00:00"
#: ignored when comparing a run against expected/
SKIP_DIRS = {"landing", "reports", "snapshots", "logs", "cache"}


def scenarios() -> list[str]:
    return sorted(p.name for p in FIX.iterdir()
                  if (p / "scenario.yaml").is_file())


def load_scenario(name: str) -> dict:
    sc = yaml.safe_load((FIX / name / "scenario.yaml").read_text())
    sc["dir"] = FIX / name
    return sc


def canon_url(url: str, params=None) -> str:
    """Scheme://host/path?sorted-query (params merged), for route keys."""
    parts = urlsplit(url)
    q = parse_qsl(parts.query, keep_blank_values=True)
    if params:
        items = params.items() if isinstance(params, dict) else params
        q += [(str(k), str(v)) for k, v in items if v is not None]
    return urlunsplit((parts.scheme, parts.netloc, parts.path,
                       urlencode(sorted(q)), ""))


class FakeNet:
    """Serves scenario routes; unknown URLs get ``default`` (404)."""

    def __init__(self, sc: dict):
        self.sc = sc
        self.base = sc["dir"]
        self.routes = []
        for r in sc.get("routes") or []:
            r = dict(r)
            r["key"] = canon_url(r["url"]) if not r.get("prefix") else r["url"]
            self.routes.append(r)
        self.default = sc.get("default") or {"status": 404}
        self.log: list[str] = []

    # -- route resolution
    def reply(self, method: str, url: str, params=None, body=b""):
        key = canon_url(url, params)
        self.log.append(f"{method} {key}")
        body_s = body.decode() if isinstance(body, bytes) else str(body or "")
        for r in self.routes:
            if r.get("method", "GET") != method:
                continue
            hit = key.startswith(r["key"]) if r.get("prefix") \
                else key == r["key"]
            if hit and r.get("body_contains") and \
                    r["body_contains"] not in body_s:
                hit = False
            if hit:
                return self._render(r, key)
        for d in self.sc.get("defaults") or []:
            if key.startswith(d["prefix"]):
                return self._render(d, key)
        return self._render(self.default, key)

    def _render(self, r: dict, key: str):
        status = int(r.get("status", 200))
        if "file" in r:
            content = (self.base / "payloads" / r["file"]).read_bytes()
        elif "json" in r:
            content = json.dumps(r["json"]).encode()
        else:
            content = str(r.get("text", "")).encode()
        return status, content, dict(r.get("headers") or {})

    # -- patched transports
    def session_request(self, sess, method, url, params=None, data=None,
                        json=None, headers=None, **kw):
        body = data if data is not None else (
            __import__("json").dumps(json).encode() if json is not None
            else b"")
        status, content, hdrs = self.reply(method.upper(), url, params, body)
        resp = requests.Response()
        resp.status_code = status
        resp._content = content
        resp.headers.update(hdrs)
        resp.url = canon_url(url, params)
        resp.encoding = "utf-8"
        resp.reason = "OK" if status < 400 else "ERR"
        resp.request = requests.Request(method, resp.url).prepare()
        return resp

    def urlopen(self, req, timeout=None, **kw):
        url = req.full_url if isinstance(req, urllib.request.Request) else req
        status, content, hdrs = self.reply("GET", url)
        if status >= 400:
            raise urllib.error.HTTPError(url, status, "ERR", hdrs, None)
        return contextlib.closing(_Body(content))


class _Body(io.BytesIO):
    def close(self):  # contextlib.closing calls this
        super().close()


class _CutNet(FakeNet):
    """Replay runs: any request reaching the network is an error."""

    def reply(self, method, url, params=None, body=b""):
        self.log.append(f"{method} {canon_url(url, params)}")
        raise requests.ConnectionError(f"network cut (replay): {url}")


class _CutTicker:
    def __init__(self, *a, **k):
        raise RuntimeError("network cut (replay): yfinance")


class FakeTicker:
    def __init__(self, sc: dict, ticker: str):
        self.t = ticker
        self.spec = (sc.get("yfinance") or {}).get(ticker) or {}
        self.base = sc["dir"] / "payloads"

    def _frame(self, key: str) -> pd.DataFrame | None:
        f = self.spec.get(key)
        return pd.read_parquet(self.base / f) if f else None

    def history(self, period=None, start=None, auto_adjust=True,
                actions=True, **kw):
        df = self._frame("history")
        if df is None:
            return pd.DataFrame()
        if start is not None:
            ts = pd.Timestamp(start)
            if df.index.tz is not None:
                ts = ts.tz_localize(df.index.tz)
            df = df[df.index >= ts]
        elif period == "3mo":
            df = df.tail(63)
        return df

    def get_info(self):
        if "info" not in self.spec:
            raise RuntimeError(f"no info for {self.t}")
        return dict(self.spec["info"])

    @property
    def info(self):
        return self.get_info()

    @property
    def fast_info(self):
        fi = self.spec.get("fast_info")
        if fi is None:
            raise RuntimeError(f"no fast_info for {self.t}")
        return type("FI", (), dict(fi))()

    def get_earnings_dates(self, limit=12):
        df = self._frame("earnings")
        return None if df is None else df.head(limit)


@contextlib.contextmanager
def fake_world(sc: dict, offline: bool = False):
    """Patch the network + clock for one scenario run (``offline``: every
    request fails -- a replay must not need the network)."""
    import time_machine
    import yfinance

    net = _CutNet(sc) if offline else FakeNet(sc)
    saved = (requests.sessions.Session.request, urllib.request.urlopen,
             yfinance.Ticker, time.sleep)
    requests.sessions.Session.request = (
        lambda self, method, url, **kw: net.session_request(
            self, method, url, **kw))
    urllib.request.urlopen = net.urlopen
    yfinance.Ticker = (_CutTicker if offline
                       else (lambda t, *a, **k: FakeTicker(sc, t)))
    time.sleep = lambda s: None
    try:
        with time_machine.travel(pd.Timestamp(FROZEN).to_pydatetime(),
                                 tick=False):
            yield net
    finally:
        (requests.sessions.Session.request, urllib.request.urlopen,
         yfinance.Ticker, time.sleep) = saved


def make_cfg(sc: dict, root: Path) -> dict:
    """Plain (mutable) config dict for the scenario's scratch root."""
    from alpha_engine.config import load_config

    def _thaw(x):
        if isinstance(x, dict):
            return {k: _thaw(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_thaw(v) for v in x]
        return x

    cfg = _thaw(load_config())
    cfg["data_dir"] = str(root)
    for dotted, val in (sc.get("cfg") or {}).items():
        node = cfg
        *head, last = dotted.split(".")
        for k in head:
            node = node.setdefault(k, {})
        node[last] = val
    return cfg


def seed(sc: dict, root: Path) -> None:
    src = sc["dir"] / "seed"
    if src.is_dir():
        shutil.copytree(src, root, dirs_exist_ok=True)


def run_scenario(sc: dict, root: Path, replay_from: Path | None = None
                 ) -> dict:
    """Seed ``root``, run the scenario's public entry point offline and
    return its summary ({source: ok}). ``replay_from``: serve every answer
    from that data root's landing zone, network cut."""
    root.mkdir(parents=True, exist_ok=True)
    seed(sc, root)
    cfg = make_cfg(sc, root)
    env = {"ALPHA_ENGINE_DATA_DIR": str(root),
           "LSE_API_KEY": "lse_live_fixture",
           "ALPHA_ENGINE_FETCH_REPLAY": (str(Path(replay_from) / "landing")
                                         if replay_from else None)}
    old = {k: os.environ.get(k) for k in env}
    for k, v in env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        with fake_world(sc, offline=replay_from is not None) as net:
            out = _call(sc, cfg)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    out["_requests"] = len(net.log)
    return out


def _call(sc: dict, cfg: dict) -> dict:
    call = sc["call"]
    src = sc.get("source")
    if call == "factors":
        from alpha_engine.factors_ingest import refresh_factors
        res = refresh_factors(cfg, sources=[src])
        return {k: bool(v.get("ok")) for k, v in res.items()}
    if call == "ext":
        from alpha_engine.extdata import refresh_ext
        res = refresh_ext(cfg, sources=[src], tickers=sc.get("tickers"))
        return {k: bool(v.get("ok")) for k, v in res.items()}
    if call == "prices":
        from alpha_engine.ops._common import ingest_dispatch
        res = ingest_dispatch(list(sc["tickers"]), cfg, collect_stats=True)
        return {"prices": sorted(res["ok"]),
                "prices_failed": sorted(res["failed"])}
    if call == "universe":
        from alpha_engine.universe import (fetch_sp500_constituents,
                                           save_universe)
        save_universe(fetch_sp500_constituents(cfg), cfg)
        return {"universe": True}
    raise ValueError(f"unknown call {call!r}")


def data_files(root: Path) -> dict[str, Path]:
    out = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if not p.is_file() or rel.parts[0] in SKIP_DIRS:
            continue
        out[str(rel)] = p
    return out


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def changed_files(sc: dict, root: Path) -> dict[str, Path]:
    """Files the run created or modified (vs the scenario seed)."""
    seed_dir = sc["dir"] / "seed"
    out = {}
    for rel, p in data_files(root).items():
        s = seed_dir / rel
        if s.is_file() and sha(s) == sha(p):
            continue
        out[rel] = p
    return out
