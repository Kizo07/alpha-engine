"""The generic fetch engine: runs one source spec end to end.

    spec -> context (client: throttle/retry/breaker/budget, landing)
         -> body (declarative pipeline | python builder)
         -> guarded write of every output
         -> SourceResult (+ data/landing/_status/<id>.json)

Guarded write (unchanged from the legacy fetchers): a failed or empty
fetch never destroys an existing file; with no previous file a
schema-only parquet is written so the raw view always exists.
"""
from __future__ import annotations

import importlib
import logging
import os
import time
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from . import landing as _landing
from .client import Client, Run
from .spec import SourceSpec, load_source_specs

logger = logging.getLogger("alpha_engine.fetch")

GATE_ENV = "ALPHA_ENGINE_SOURCE_GATE"


# ------------------------------------------------------------- helpers
def resolve(ref: str):
    """``module:function`` -> the callable."""
    mod, _, fn = ref.partition(":")
    return getattr(importlib.import_module(mod), fn)


def cfg_get(cfg: dict | None, dotted: str, default=None):
    node: Any = cfg or {}
    for k in dotted.split("."):
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node if node is not None else default


def setting_value(cfg: dict | None, v):
    """``{cfg: a.b, default: x}`` -> config value (else default)."""
    if isinstance(v, dict) and "cfg" in v and set(v) <= {"cfg", "default"}:
        return cfg_get(cfg, v["cfg"], v.get("default"))
    return v


@dataclass
class SourceResult:
    source: str
    group: str
    severity: str
    ok: bool                     # legacy CLI semantics (exit codes)
    outcome: str                 # fresh|partial|stale|failed|disabled
    paths: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    calls: int = 0
    requests_ok: int = 0
    requests_failed: int = 0
    items_ok: int = 0
    items_failed: int = 0
    dead: dict = field(default_factory=dict)
    budget_hit: bool = False
    landing: dict | None = None
    started_at: str = ""
    finished_at: str = ""
    seconds: float = 0.0
    info: dict = field(default_factory=dict)
    frames: dict = field(default_factory=dict, repr=False)

    @property
    def path(self) -> str:
        if len(self.paths) == 1:
            return next(iter(self.paths.values()))
        return str({k: Path(v) for k, v in self.paths.items()})

    def legacy(self) -> dict:
        """The historical per-source summary entry."""
        if self.ok:
            return {"ok": True, "path": self.path}
        return {"ok": False, "error": (self.error or "")[:200]}

    def record(self) -> dict:
        """JSON-able status record (no frames, scalar info only)."""
        d = {f.name: getattr(self, f.name) for f in fields(self)
             if f.name not in ("frames", "info")}
        d["info"] = {k: v for k, v in self.info.items()
                     if isinstance(v, (str, int, float, bool, type(None)))}
        return d


# ------------------------------------------------------------- context
class FetchContext:
    """What a builder / pipeline gets: config, settings, client, paths."""

    def __init__(self, spec: SourceSpec, cfg: dict, client: Client,
                 tickers: list[str] | None, options: dict | None):
        self.spec = spec
        self.cfg = cfg
        self.client = client
        self.run: Run = client.run
        self.tickers = tickers
        self.options = dict(options or {})
        self.info: dict = {}
        self.items_ok = 0
        self.items_failed = 0
        self.completed = False      # body reached its write (strict report)
        self.log = logging.getLogger(f"alpha_engine.fetch.{spec.id}")

    # settings / config
    def setting(self, key: str, default=None):
        v = setting_value(self.cfg, self.spec.settings.get(key, default))
        return default if v is None else v

    def out_path(self, name: str | None = None) -> Path:
        return output_path(self.spec, self.spec.output(name), self.cfg)

    @property
    def data_dir(self) -> Path:
        from ..config import data_dir
        return data_dir(self.cfg)

    # requests (all through the engine client)
    def get(self, url: str, **kw):
        return self.client.request(url, **kw)

    def get_bytes(self, url: str, **kw):
        return self.client.get_bytes(url, **kw)

    def get_text(self, url: str, **kw):
        return self.client.get_text(url, **kw)

    def get_json(self, url: str, **kw):
        return self.client.get_json(url, **kw)

    def yf(self, ticker: str, call: str, **args):
        return self.client.yf(ticker, call, **args)

    def item(self, ok: bool) -> None:
        if ok:
            self.items_ok += 1
        else:
            self.items_failed += 1


_LOCATIONS: dict[tuple, str | None] = {}


def dataset_location(dataset: str, cfg: dict | None) -> str | None:
    """``origin.location`` of a dataset spec (cheap YAML read; the full
    validated load costs ~1 s and is not needed on the fetch path)."""
    import yaml

    from ..config import ROOT

    root = ROOT / (cfg or {}).get("datasets_dir", "datasets")
    hits = sorted(root.glob(f"*/{dataset}.yaml"))
    if not hits:
        return None
    key = (str(hits[0]), hits[0].stat().st_mtime_ns)
    if key not in _LOCATIONS:
        spec = yaml.safe_load(hits[0].read_text()) or {}
        _LOCATIONS[key] = (spec.get("origin") or {}).get("location")
    return _LOCATIONS[key]


def output_path(spec: SourceSpec, out, cfg: dict | None) -> Path:
    from ..config import data_dir

    rel = out.path or dataset_location(out.dataset, cfg) \
        or f"ext/{out.dataset}.parquet"
    return data_dir(cfg) / rel


# ------------------------------------------------------------- writes
def empty_frame(out) -> pd.DataFrame:
    df = pd.DataFrame(columns=list(out.empty_columns))
    dtypes = {c: "float64" for c in out.empty_float}
    dtypes.update(out.empty_dtypes)
    return df.astype(dtypes) if dtypes else df


def _to_parquet(df: pd.DataFrame, path: Path, out) -> None:
    if out.parquet_index is None:
        df.to_parquet(path)
    else:
        df.to_parquet(path, index=out.parquet_index)


def guarded_write(path: Path, df: pd.DataFrame | None, out,
                  log=logger) -> bool:
    """Persist ``df``; an empty/None result keeps the previous file
    (schema-only when there is none). True when new data was written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if df is None or df.empty:
        if path.exists():
            log.warning("empty result for %s; keeping previous file",
                        path.name)
            return False
        _to_parquet(empty_frame(out), path, out)
        return False
    _to_parquet(df, path, out)
    return True


def keep_or_schema(path: Path, out, log=logger) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        _to_parquet(empty_frame(out), path, out)
        log.warning("wrote schema-only %s", path)


# ------------------------------------------------------------- engine
def _secret_headers(spec: SourceSpec, cfg: dict) -> dict:
    if not spec.auth:
        return {}
    return {spec.auth["header"]: resolve(spec.auth["loader"])(cfg)}


def _min_interval(spec: SourceSpec, cfg: dict) -> float:
    rl = spec.rate_limit
    gap = float(setting_value(cfg, rl.min_interval_s) or 0)
    per_min = setting_value(cfg, rl.calls_per_min)
    if per_min:
        gap = max(gap, 60.0 / float(per_min))
    return gap


def _budget(spec: SourceSpec, cfg: dict) -> float:
    return float(setting_value(cfg, spec.budget_s) or 0)


def _disabled(spec: SourceSpec, cfg: dict) -> set[str]:
    v = setting_value(cfg, spec.disabled_endpoints)
    if isinstance(v, (list, tuple, set)):
        return set(v)
    return set()


def _make_context(spec: SourceSpec, cfg: dict, tickers=None,
                  options=None) -> FetchContext:
    lc = _landing.landing_cfg(cfg)
    replay_root = _landing.replay_root()
    replay = _landing.Replay(replay_root, spec.id) if replay_root else None
    writer = None
    if lc["enabled"] and spec.landing.enabled and replay is None:
        writer = _landing.LandingWriter(_landing.landing_root(cfg), spec.id,
                                        lc, spec.landing.max_payload_mb)
    run = Run(spec.id, _budget(spec, cfg), _min_interval(spec, cfg),
              spec.retry, _disabled(spec, cfg))
    client = Client(spec, run, landing=writer, replay=replay,
                    secret_headers=_secret_headers(spec, cfg))
    return FetchContext(spec, cfg, client, tickers, options)


def adhoc_context(source: str, cfg: dict | None = None,
                  tickers=None, options=None) -> FetchContext:
    """A source's client/context for library calls made outside
    :func:`run_source` (``download_yahoo(t)``, ``ingest_ticker(t)``):
    same throttle/retry/landing, no status record."""
    from ..config import resolve_config

    cfg = resolve_config(cfg)
    return _make_context(load_source_specs(cfg)[source], cfg, tickers,
                         options)


def run_source(source: str, cfg: dict | None = None,
               tickers: list[str] | None = None,
               options: dict | None = None,
               record_status: bool = True,
               keep_frames: bool = False) -> SourceResult:
    """Fetch one source into its dataset file(s). Never raises for a
    ``guarded`` source (the result says what happened); a ``strict``
    source re-raises its error after recording it. ``keep_frames``
    returns the written frames in ``result.frames``."""
    from ..config import resolve_config

    cfg = resolve_config(cfg)
    spec = load_source_specs(cfg)[source]
    t0 = time.perf_counter()
    res = SourceResult(source=spec.id, group=spec.group,
                       severity=spec.severity, ok=False, outcome="failed",
                       started_at=datetime.now(timezone.utc).isoformat(
                           timespec="seconds"))
    if spec.disabled:
        res.ok, res.outcome = True, "disabled"
        res.error = "disabled in its source spec"
        return _finish(res, cfg, t0, record_status)
    raised: BaseException | None = None
    ctx = None
    try:
        ctx = _make_context(spec, cfg, tickers, options)
        _execute(spec, ctx, res)
        if not keep_frames:
            res.frames = {}
    except Exception as e:  # noqa: BLE001 - strict sources / auth
        raised = e
        res.ok, res.outcome = False, "failed"
        res.error = str(e)
        logger.error("source %s failed: %s", spec.id, e)
    finally:
        if ctx is not None:
            ctx.client.close()
    if ctx is None:
        _finish(res, cfg, t0, record_status)
        if spec.write == "strict":
            raise raised
        return res
    run, writer = ctx.run, ctx.client.landing
    res.calls, res.requests_ok, res.requests_failed = run.calls, run.ok, \
        run.failed
    res.dead, res.budget_hit = run.dead_map(), run.budget_hit
    if writer is not None:
        res.landing = writer.stats()
        try:
            _landing.prune(_landing.landing_root(cfg), spec.id,
                           _landing.landing_cfg(cfg))
        except OSError as e:  # pruning never fails a fetch
            logger.warning("landing prune %s: %s", spec.id, e)
    _finish(res, cfg, t0, record_status)
    if raised is not None and spec.write == "strict":
        raise raised
    return res


def _finish(res: SourceResult, cfg, t0, record_status) -> SourceResult:
    res.seconds = round(time.perf_counter() - t0, 3)
    res.finished_at = datetime.now(timezone.utc).isoformat(
        timespec="seconds")
    if record_status:
        try:
            _landing.write_status(cfg, res.record())
        except OSError as e:
            logger.warning("source status %s not written: %s", res.source, e)
    return res


def _execute(spec: SourceSpec, ctx: FetchContext, res: SourceResult) -> None:
    run = ctx.run
    body_error: Exception | None = None
    frames: dict | None = None
    try:
        if spec.kind in ("http", "yfinance"):
            from .pipeline import run_pipeline
            out = run_pipeline(spec, ctx)
        else:
            out = resolve(spec.builder)(ctx)
        frames = _as_frames(spec, out)
        ctx.completed = True
    except Fatal as e:          # precondition: nothing written, ok=False
        raise (e.__cause__ or e)
    except Exception as e:  # noqa: BLE001 - guarded semantics below
        if spec.write == "strict":
            raise
        body_error = e
        logger.error("fetch %s failed: %s", spec.id, e)
    res.items_ok, res.items_failed = ctx.items_ok, ctx.items_failed
    budget_drop = run.budget_hit and spec.on_budget == "keep"
    wrote_any = False
    written_outputs = 0
    for o in spec.outputs:
        name = o.name or o.dataset
        if o.self_written:
            continue
        written_outputs += 1
        path = output_path(spec, o, ctx.cfg)
        res.paths[name] = str(path)
        if body_error is not None or budget_drop:
            keep_or_schema(path, o, ctx.log)
            continue
        wrote_any |= guarded_write(path, (frames or {}).get(name), o,
                                   ctx.log)
    if frames:
        res.frames = {k: v for k, v in frames.items()
                      if isinstance(v, pd.DataFrame)}
    res.paths.update(ctx.info.pop("paths", {}) or {})
    res.info = ctx.info
    if body_error is not None or budget_drop:
        res.outcome = "stale"
        res.error = str(body_error) if body_error else \
            f"budget {run.budget_s:.0f}s exhausted (previous file kept)"
    elif written_outputs and not wrote_any:
        res.outcome = "stale"       # empty result: previous file kept
        res.error = "empty result (previous file kept)"
    elif run.budget_hit or run.dead_map() or ctx.items_failed:
        res.outcome = "partial"
    else:
        res.outcome = "fresh"
    if spec.min_ok_fraction is not None:
        n = ctx.items_ok + ctx.items_failed
        if n and ctx.items_ok / n < spec.min_ok_fraction:
            res.outcome = "failed"
            res.error = (f"{ctx.items_failed}/{n} items failed (< "
                         f"{spec.min_ok_fraction:.0%} ok)")
    res.ok = True
    if run.budget_hit and spec.report != "strict":
        # legacy runs had no budget: the step's `timeout` killed them
        # (exit 124). Keep that visible: exit 1 + the reason.
        res.ok = False
        res.error = res.error or (f"{spec.id}: budget {run.budget_s:.0f}s "
                                  "exhausted")
    if spec.report == "strict":
        problems = []
        if not ctx.completed:
            problems.append("fetch failed (previous parquet kept)")
        if run.budget_hit:
            problems.append(f"budget {run.budget_s:.0f}s exhausted "
                            "(partial results kept)")
        dead = run.dead_map()
        if dead:
            problems.append(f"dead endpoints {dead} (if permanent, list "
                            "them in ext_data.lse.disabled_endpoints)")
        logger.warning("%s done: %s", spec.id, run.summary())
        if problems:
            res.ok = False
            res.error = f"{spec.id}: " + "; ".join(problems)


class Fatal(RuntimeError):
    """A precondition failed (no key, no universe): the source fails
    without touching its files, as the legacy fetchers did when they
    raised before their guarded write."""


def fatal(e: Exception) -> Fatal:
    f = Fatal(str(e))
    f.__cause__ = e
    return f


def _as_frames(spec: SourceSpec, out) -> dict | None:
    if out is None:
        return None
    if isinstance(out, pd.DataFrame):
        return {spec.outputs[0].name or spec.outputs[0].dataset: out}
    if isinstance(out, dict):
        return out
    raise TypeError(f"{spec.id}: builder returned {type(out).__name__}")


# ------------------------------------------------------------- groups
def run_sources(group: str, cfg: dict | None = None,
                sources: list[str] | None = None,
                tickers: list[str] | None = None,
                unknown: str = "raise") -> dict[str, SourceResult]:
    """Run a group's sources in registry order with per-source tolerance.
    ``unknown``: ``raise`` (ext) or ``ignore`` (factors) for names not in
    the group."""
    from ..config import resolve_config
    from .spec import group_names

    cfg = resolve_config(cfg)
    names = group_names(group, cfg)
    if sources is not None:
        bad = [s for s in sources if s not in names]
        if bad and unknown == "raise":
            raise ValueError(f"unknown {group} sources: {bad}; "
                             f"known: {sorted(names)}")
        names = [n for n in names if n in sources]
    out: dict[str, SourceResult] = {}
    for name in names:
        try:
            out[name] = run_source(name, cfg, tickers=tickers)
        except Exception as e:  # noqa: BLE001 - strict sources
            out[name] = SourceResult(
                source=name, group=group, severity="warn", ok=False,
                outcome="failed", error=str(e))
    return out


def gate_enabled(cfg: dict | None) -> bool:
    if os.environ.get(GATE_ENV, "").strip().lower() in ("0", "off", "false"):
        return False
    return bool(cfg_get(cfg, "fetch.gate", True))
