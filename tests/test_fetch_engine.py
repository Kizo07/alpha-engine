"""Fetch engine contract (v2 P4): spec registry, fail-fast retry +
circuit breaker + budget, landing zone (dedupe, caps, prune), guarded
writes, and block/warn severity stopping a snapshot publish."""
from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml

import source_harness as sh
from alpha_engine.fetch import client as fc
from alpha_engine.fetch import engine, gate, landing
from alpha_engine.fetch.spec import (Retry, SourceSpec, load_source_specs,
                                     validate_source_specs)

ROOT = Path(__file__).resolve().parents[1]


def _registry():
    specs = load_source_specs()
    assert validate_source_specs() == []
    assert len(specs) == 26        # 7 factor + 17 ext + universe + prices
    by_group = {g: sorted(s.id for s in specs.values() if s.group == g)
                for g in ("factors", "ext", "prices")}
    assert len(by_group["factors"]) == 7 and len(by_group["ext"]) == 17
    scen = set(sh.scenarios())
    # sources whose upstream terms bar redistributing even sample payloads
    # (Yahoo, Cboe, London Strategic Edge) ship without recorded fixtures
    no_fixture = {"benchmarks", "earnings", "cboe", "prices", "lse_stocks_daily",
                  "lse_yields_daily", "lse_fundamentals", "lse_insider"}
    for sid in specs:
        if sid in no_fixture:
            continue
        assert sid in scen or any(n.startswith(sid + "_") for n in scen), sid
    block = sorted(s.id for s in specs.values() if s.severity == "block")
    assert block == ["ff", "pit_universe", "prices", "universe"]
    with pytest.raises(ValueError, match="needs a pipeline"):
        SourceSpec.model_validate({"id": "x", "group": "ext", "order": 99,
                                   "description": "d", "kind": "http",
                                   "outputs": [{"dataset": "fred_series"}]})


class _Script:
    """Scripted transport: url substring -> list of (status, body)."""

    def __init__(self, monkeypatch, plan):
        self.plan = {k: list(v) for k, v in plan.items()}
        self.calls: list[str] = []
        self.sleeps: list[float] = []
        monkeypatch.setattr(fc, "_send_requests", self.send)
        monkeypatch.setattr(fc.time, "sleep", self.sleeps.append)

    def send(self, session, method, url, headers, body, timeout):
        self.calls.append(url)
        for k, answers in self.plan.items():
            if k in url:
                st, content = answers.pop(0) if len(answers) > 1 \
                    else answers[0]
                hdr = {"Retry-After": "7"} if st == 429 else {}
                return fc.Reply(st, content, hdr)
        raise ConnectionError("unscripted")


def _client(tmp_path, retry=None, budget=0.0, disabled=()):
    spec = load_source_specs()["fred"]
    run = fc.Run("t", budget, 0.0, retry or Retry(), disabled)
    w = landing.LandingWriter(tmp_path / "landing", "t",
                              landing.landing_cfg({}), None)
    return fc.Client(spec, run, landing=w), w


def _client_semantics(tmp_path, monkeypatch):
    net = _Script(monkeypatch, {
        "/ok": [(503, b""), (429, b""), (200, b"same")],
        "/twin": [(200, b"same")],
        "/nf": [(404, b"")],
        "/gone": [(410, b"")],
        "/forbid": [(403, b"")],
        "/big": [(200, b"x" * 2048)],
    })
    c, w = _client(tmp_path)
    assert c.get_bytes("https://h/ok") == b"same"          # 503, 429 retried
    assert net.sleeps == [1.0, 7.0]                        # backoff, Retry-After
    assert c.get_bytes("https://h/twin") == b"same"
    with pytest.raises(fc.HttpError):                      # 404 not retried
        c.request("https://h/nf", endpoint="nf")
    assert net.calls.count("https://h/nf") == 1
    with pytest.raises(fc.HttpError):
        c.request("https://h/gone", endpoint="gone")
    with pytest.raises(fc.Skip):                           # 410 killed it
        c.request("https://h/gone", endpoint="gone")
    assert net.calls.count("https://h/gone") == 1
    c.request("https://h/twin", endpoint="other")          # others still fine
    with pytest.raises(fc.HttpError):
        c.request("https://h/forbid", endpoint="forbid")
    with pytest.raises(fc.Skip):                           # 403 kills all
        c.request("https://h/twin", endpoint="other")
    assert c.run.dead_map() == {"gone": "HTTP 410", "*": "HTTP 403"}
    # landing: every answer recorded in order, identical payloads stored once
    man = [json.loads(ln) for ln in
           (w.dir / "manifest.jsonl").read_text().splitlines()]
    assert [m["status"] for m in man][:3] == [503, 429, 200]
    assert w.stats()["deduped"] == 2 and w.stats()["new_files"] == 1
    assert len(list((w.src_dir / "objects").iterdir())) == 1
    # replay serves the recorded answers by request key, network unused
    rp = landing.Replay(tmp_path / "landing", "t")
    spec = load_source_specs()["fred"]
    c2 = fc.Client(spec, fc.Run("t", 0, 0, Retry(), ()), replay=rp)
    assert c2.get_bytes("https://h/ok") == b"same"
    # size cap: oversize answers are fetched but not landed
    small = landing.LandingWriter(tmp_path / "landing", "cap",
                                  {"max_payload_mb": 0.001}, None)
    small.put("k", "https://h/big", fc.Reply(200, b"x" * 2048))
    assert small.stats()["oversize"] == 1
    assert not any((small.src_dir / "objects").iterdir())


def _breaker_budget_disabled(tmp_path, monkeypatch):
    _Script(monkeypatch, {"/bad": [(400, b"")], "/nf": [(404, b"")],
                          "/ok": [(200, b"1")]})
    c, _ = _client(tmp_path, Retry(break_client=3, not_found_ok=True),
                   disabled={"off"})
    assert c.request("https://h/nf", endpoint="nf") is None   # expected miss
    for _ in range(3):
        with pytest.raises(fc.HttpError):
            c.request("https://h/bad", endpoint="bad")
    with pytest.raises(fc.Skip):
        c.request("https://h/bad", endpoint="bad")
    with pytest.raises(fc.Skip, match="disabled by config"):
        c.request("https://h/ok", endpoint="off")
    assert c.run.dead_map() == {"bad": "3 consecutive failures"}
    c.run.deadline = 0                                     # budget spent
    with pytest.raises(fc.Skip, match="budget"):
        c.request("https://h/ok", endpoint="ok")
    assert c.run.budget_hit


def _landing_prune(tmp_path):
    root = tmp_path / "landing"
    w = landing.LandingWriter(root, "s", landing.landing_cfg({}), None)
    w.put("a", "u1", fc.Reply(200, b"today"))
    for days, body in ((40, b"old"), (2, b"recent" * 400)):
        d = root / "s" / (datetime.now() - timedelta(days=days)).strftime(
            "%Y-%m-%d")
        d.mkdir()
        obj = root / "s" / "objects" / f"h{days}"
        obj.write_bytes(body)
        os.link(obj, d / "00001-x")
    removed = landing.prune(root, "s", {"keep_days": 30,
                                        "max_source_mb": 0.002})
    assert len(removed) == 2                     # >30 days, then over the cap
    assert [p.name for p in (root / "s").iterdir() if p.name != "objects"] \
        == [w.day]
    assert len(list((root / "s" / "objects").iterdir())) == 1


def _scratch_cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHA_ENGINE_DATA_DIR", str(tmp_path / "data"))
    return sh.make_cfg({"cfg": {}}, tmp_path / "data")


def _guarded_write_and_kill_switch(tmp_path, monkeypatch):
    cfg = _scratch_cfg(tmp_path, monkeypatch)
    _Script(monkeypatch, {"fredgraph": [(500, b"")]})
    res = engine.run_source("fred", cfg)                   # nothing parsed
    out = Path(res.paths["fred_series"])
    assert res.ok and res.outcome == "stale" and res.items_failed == 4
    assert list(pd.read_parquet(out).columns) == ["series", "date", "value"]
    prev = pd.DataFrame({"series": ["X"], "date": [pd.Timestamp("2026-01-01")],
                         "value": [1.0]})
    prev.to_parquet(out)
    res = engine.run_source("fred", cfg)                   # previous kept
    assert res.outcome == "stale"
    pd.testing.assert_frame_equal(pd.read_parquet(out), prev)
    st = landing.read_statuses(cfg)["fred"]
    assert st["outcome"] == "stale" and st["severity"] == "warn"
    # spec-level kill switch
    sdir = tmp_path / "sources"
    shutil.copytree(ROOT / "sources", sdir)
    spec = yaml.safe_load((sdir / "fred.yaml").read_text())
    (sdir / "fred.yaml").write_text(yaml.safe_dump({**spec, "disabled": True}))
    res = engine.run_source("fred", {**cfg, "sources_dir": str(sdir)})
    assert res.ok and res.outcome == "disabled" and res.calls == 0


def _severity_gate(tmp_path, monkeypatch):
    from alpha_engine.store import SnapshotError, build_snapshot

    cfg = _scratch_cfg(tmp_path, monkeypatch)
    now = datetime.now(timezone.utc)

    def status(sid, outcome, at):
        landing.write_status(cfg, {"source": sid, "outcome": outcome,
                                   "ok": True, "error": "boom",
                                   "finished_at": at.isoformat()})

    status("fred", "stale", now)                           # warn: reported only
    assert gate.blocking_failures(cfg) == []
    status("ff", "stale", now)                             # block
    assert [b.split(":")[0] for b in gate.blocking_failures(cfg)] == ["ff"]
    monkeypatch.setenv(gate.JOB_ENV, (now + timedelta(seconds=5)).isoformat())
    assert gate.blocking_failures(cfg) == []               # earlier job's failure
    monkeypatch.delenv(gate.JOB_ENV)
    with pytest.raises(SnapshotError, match="block-severity.*ff"):
        build_snapshot(cfg)
    monkeypatch.setenv(engine.GATE_ENV, "off")
    assert gate.blocking_failures(cfg) == []
    digest = gate.sources_digest(cfg)
    assert digest["ff"]["severity"] == "block"
    assert digest["fred"]["outcome"] == "stale"


def test_fetch_engine_contract(tmp_path, monkeypatch):
    _registry()
    _client_semantics(tmp_path / "a", monkeypatch)
    _breaker_budget_disabled(tmp_path / "b", monkeypatch)
    _landing_prune(tmp_path / "c")
    _guarded_write_and_kill_switch(tmp_path / "d", monkeypatch)
    _severity_gate(tmp_path / "e", monkeypatch)
