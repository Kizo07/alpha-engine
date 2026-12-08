"""Source specs (``sources/*.yaml``): typed, validated, frozen.

One YAML file per source. The model is the reference; see
``docs/SOURCES.md`` for a walkthrough. Values written as
``{cfg: dotted.key, default: x}`` are resolved from ``config.yaml`` at
run time, so operators keep tuning ``config.yaml`` as before.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, \
    model_validator

GROUPS = ("factors", "ext", "prices")
KINDS = ("http", "yfinance", "python", "lse")
SEVERITIES = ("block", "warn")


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Retry(_Frozen):
    """Fail-fast retry policy (P0 LSE semantics, now for every source)."""
    max_attempts: int = 4
    #: statuses retried (network errors / timeouts are always retried)
    retry_on: tuple[int, ...] = (429, 500, 502, 503, 504)
    #: one answer kills the endpoint for the rest of the run
    kill_on: tuple[int, ...] = (410,)
    #: one answer kills EVERY endpoint of the run (key / plan level)
    kill_all_on: tuple[int, ...] = (401, 403)
    #: consecutive non-retried client errors / retry-exhausted failures
    #: that kill an endpoint (null = never)
    break_client: int | None = 25
    break_transient: int | None = 5
    backoff_cap_s: float = 8.0
    retry_after_cap_s: float = 60.0
    #: 404 is an expected miss (no such series / year / article): the
    #: request yields nothing and is not counted against the endpoint
    not_found_ok: bool = False
    #: alternate requests/urllib between attempts (hosts that stall one
    #: HTTP stack; FRED, SEC)
    alternate_stack: bool = False


class RateLimit(_Frozen):
    #: minimum spacing between HTTP attempts (seconds; may be a cfg ref)
    min_interval_s: Any = 0.0
    #: alternative cap: calls per minute (spacing = 60 / calls_per_min)
    calls_per_min: Any = None


class Landing(_Frozen):
    enabled: bool = True
    #: payloads above this are fetched but not landed (recorded as such)
    max_payload_mb: float = 256.0


class Output(_Frozen):
    #: dataset id (must exist under datasets/)
    dataset: str
    #: short name a builder returns frames under (default: the dataset)
    name: str | None = None
    #: data-root relative path; default = the dataset's origin.location.
    #: ``{item}`` makes a per-item file (yfinance benchmarks)
    path: str | None = None
    #: columns (+ float64 columns) of the schema-only file written when a
    #: fetch fails and no previous file exists
    empty_columns: tuple[str, ...] = ()
    empty_float: tuple[str, ...] = ()
    empty_dtypes: dict[str, str] = Field(default_factory=dict)
    #: written by the builder itself (price leg, LSE side tables)
    self_written: bool = False
    #: ``DataFrame.to_parquet(index=...)``
    parquet_index: bool | None = None


class Pipeline(_Frozen):
    """Declarative item pipeline shared by the ``http`` / ``yfinance``
    kinds: items -> request -> decode -> parse -> combine -> post."""
    items: list[dict[str, Any]] = Field(default_factory=list)
    url: str | None = None
    method: Literal["GET", "POST"] = "GET"
    params: dict[str, Any] = Field(default_factory=dict)
    json_body: Any = None
    decode: Literal["bytes", "text", "json", "zip_text", "frame",
                    "object"] = "text"
    encoding: str = "utf-8"
    #: yfinance call (yfinance kind): history | info | fast_info | earnings_dates
    call: str | None = None
    call_args: dict[str, Any] = Field(default_factory=dict)
    #: ``module:function``; the decoded payload is the first argument
    parse: str
    parse_args: dict[str, Any] = Field(default_factory=dict)
    #: columns added to every parsed frame (templates)
    assign: dict[str, Any] = Field(default_factory=dict)
    #: per-item failure: skip it (tolerance) or fail the source
    item_errors: Literal["skip", "fail"] = "skip"
    #: parsed results: frames (concat) or row dicts (DataFrame(records))
    combine: Literal["concat", "concat_ignore_index", "records",
                     "single", "list"] = "concat"
    #: nothing parsed: ``raise`` (guarded: previous file kept) or
    #: ``empty`` (empty frame -> previous file kept / schema-only)
    if_empty: Literal["raise", "empty"] = "raise"
    #: ordered pandas steps after combine (whitelisted ops)
    post: list[dict[str, Any]] = Field(default_factory=list)


class SourceSpec(_Frozen):
    id: str
    group: Literal["factors", "ext", "prices"]
    #: position in its group's registry (CLI order, ``ext list``)
    order: int
    description: str
    kind: Literal["http", "yfinance", "python", "lse"]
    outputs: tuple[Output, ...]
    cadence: Literal["daily", "weekly", "monthly", "manual"] = "daily"
    severity: Literal["block", "warn"] = "warn"
    #: ``guarded``: a failed fetch keeps the previous file (schema-only
    #: when none) and the source still reports ok; ``strict``: the error
    #: propagates (nothing written)
    write: Literal["guarded", "strict"] = "guarded"
    #: ``strict``: budget exhaustion, a dead endpoint or a failed body
    #: also turn ``ok`` false (exit 1 in ``ext refresh``)
    report: Literal["lenient", "strict"] = "lenient"
    #: budget run out on a full-refresh source: ``keep`` the previous file
    #: (partial data would shrink it) or ``write`` the partial merge
    #: (incremental sources)
    on_budget: Literal["keep", "write"] = "keep"
    #: price leg: below this ok fraction the source counts as failed
    min_ok_fraction: float | None = None
    disabled: bool = False
    disabled_endpoints: Any = ()
    budget_s: Any = 0
    timeout_s: tuple[float, float] = (5.0, 60.0)
    ua: str = "default"
    headers: dict[str, str] = Field(default_factory=dict)
    #: ``module:function`` returning a secret header value (never landed,
    #: never logged); e.g. the LSE key from env / key file
    auth: dict[str, str] | None = None
    base_url: str | None = None
    rate_limit: RateLimit = RateLimit()
    retry: Retry = Retry()
    landing: Landing = Landing()
    #: incremental window (documentation + builder setting)
    incremental: dict[str, Any] = Field(default_factory=dict)
    #: builder / pipeline settings (cfg refs allowed)
    settings: dict[str, Any] = Field(default_factory=dict)
    pipeline: Pipeline | None = None
    builder: str | None = None

    @field_validator("id")
    @classmethod
    def _id(cls, v: str) -> str:
        if not v.replace("_", "").isalnum():
            raise ValueError(f"source id must be [a-z0-9_]: {v!r}")
        return v

    @model_validator(mode="after")
    def _kind_body(self):
        if self.kind in ("http", "yfinance"):
            if self.pipeline is None:
                raise ValueError(f"{self.id}: kind {self.kind} needs a "
                                 "pipeline")
            if self.kind == "http" and not self.pipeline.url:
                raise ValueError(f"{self.id}: http pipeline needs a url")
            if self.kind == "yfinance" and not self.pipeline.call:
                raise ValueError(f"{self.id}: yfinance pipeline needs call")
        elif not self.builder:
            raise ValueError(f"{self.id}: kind {self.kind} needs builder")
        if not self.outputs:
            raise ValueError(f"{self.id}: at least one output")
        return self

    def output(self, name: str | None = None) -> Output:
        if name is None:
            return self.outputs[0]
        for o in self.outputs:
            if (o.name or o.dataset) == name:
                return o
        raise KeyError(f"{self.id}: no output {name!r}")


def sources_dir(cfg: dict | None = None) -> Path:
    from ..config import ROOT
    rel = (cfg or {}).get("sources_dir", "sources")
    return ROOT / rel


def _read(path: Path) -> SourceSpec:
    raw = yaml.safe_load(path.read_text())
    try:
        return SourceSpec.model_validate(raw)
    except Exception as e:   # pydantic error -> name the file
        raise ValueError(f"{path.name}: {e}") from e


_CACHE: dict[tuple, dict[str, SourceSpec]] = {}


def load_source_specs(cfg: dict | None = None) -> dict[str, SourceSpec]:
    """All source specs keyed by id (cached per directory state)."""
    d = sources_dir(cfg)
    files = sorted(d.glob("*.yaml"))
    sig = (str(d), tuple((f.name, f.stat().st_mtime_ns) for f in files))
    if sig not in _CACHE:
        specs = {}
        for f in files:
            s = _read(f)
            if s.id in specs:
                raise ValueError(f"duplicate source id {s.id!r} ({f.name})")
            if f.stem != s.id:
                raise ValueError(f"{f.name}: id {s.id!r} must match the "
                                 "file name")
            specs[s.id] = s
        _CACHE.clear()
        _CACHE[sig] = specs
    return _CACHE[sig]


def group_names(group: str, cfg: dict | None = None) -> list[str]:
    specs = load_source_specs(cfg)
    return [s.id for s in sorted(specs.values(), key=lambda s: s.order)
            if s.group == group]


def validate_source_specs(cfg: dict | None = None) -> list[str]:
    """Cross-checks the model cannot do alone: outputs name real datasets,
    refs import, orders are unique per group."""
    import importlib

    from ..datasets import load_dataset_specs

    problems: list[str] = []
    specs = load_source_specs(cfg)
    datasets = load_dataset_specs(cfg)
    seen: dict[tuple[str, int], str] = {}
    for s in specs.values():
        key = (s.group, s.order)
        if key in seen:
            problems.append(f"{s.id}: order {s.order} also used by "
                            f"{seen[key]}")
        seen[key] = s.id
        for o in s.outputs:
            if o.dataset not in datasets:
                problems.append(f"{s.id}: output dataset {o.dataset!r} has "
                                "no datasets/ spec")
        refs = [s.builder] if s.builder else []
        if s.pipeline:
            refs.append(s.pipeline.parse)
            refs += [st["call"] for st in s.pipeline.post if "call" in st]
            refs += [it["parse"] for g in s.pipeline.items
                     for it in g.get("list", []) if isinstance(it, dict)
                     and "parse" in it]
        if s.auth:
            refs.append(s.auth["loader"])
        for ref in refs:
            mod, _, fn = str(ref).partition(":")
            try:
                if not hasattr(importlib.import_module(mod), fn):
                    problems.append(f"{s.id}: {ref} not found")
            except ImportError as e:
                problems.append(f"{s.id}: {ref}: {e}")
    return problems
