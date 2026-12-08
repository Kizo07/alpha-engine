"""Operation bodies, grouped by domain, registered with ``@op``.

Each module declares its ops with ``alpha_engine.core.registry.op``;
``load_all()`` imports them in a fixed order (the MCP ``tools/list``
order). Heavy libraries are imported inside op bodies only, so loading
the registry costs about what ``import pandas`` does.
"""
from __future__ import annotations

import importlib

#: domain modules, in registration (= tools/list) order
MODULES = ("data", "research", "portfolio", "viz", "spark", "admin", "meta")


def make_context(spec):
    """Shell side of an op call: the frozen config (loaded once per file
    version) and the AsOf of the pinned snapshot -- "today" is its data
    end, not the wall clock."""
    from ..config import load_config
    from ..core.registry import OpContext
    from ..store import resolve_as_of
    cfg = load_config()
    try:
        as_of = resolve_as_of(cfg=cfg)
    except Exception:  # noqa: BLE001 - no snapshot / store: ops answer it
        as_of = None
    return OpContext(cfg=cfg, as_of=as_of, op=spec.name)


def bind_context(ctx):
    """Bind the call's AsOf for every read (store.reading)."""
    import contextlib

    from ..store import reading
    return reading(ctx.as_of) if ctx.as_of is not None \
        else contextlib.nullcontext()


def load_all() -> None:
    from ..core.registry import set_context_factory
    set_context_factory(make_context, bind_context)
    for name in MODULES:
        importlib.import_module(f"{__name__}.{name}")
