"""Declarative ingest (v2 P4): ``sources/*.yaml`` + one fetch engine.

    spec.py      SourceSpec (Pydantic) + loader/validation
    client.py    throttle, fail-fast retry, circuit breaker, budget
    landing.py   raw-answer landing zone (dedupe, caps, replay), status
    pipeline.py  declarative http / yfinance item pipeline
    engine.py    run_source / run_sources, guarded writes, results
    gate.py      block/warn severity for snapshot publishes

See docs/SOURCES.md.
"""
from __future__ import annotations


def run_source(*a, **k):
    from .engine import run_source as _rs
    return _rs(*a, **k)


def run_sources(*a, **k):
    from .engine import run_sources as _rs
    return _rs(*a, **k)


def source_names(group: str, cfg: dict | None = None) -> list[str]:
    from .spec import group_names
    return group_names(group, cfg)
