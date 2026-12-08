"""The ``@op`` registry: one declaration per operation, surfaced everywhere.

An op is a function taking its typed request (``core.ontology``) and its
``OpContext`` (the frozen config + the ``AsOf`` the call computes under,
both built once by the shell adapter) and returning the answer text (JSON
for results), or raising ``OpError``::

    @op("get_price_history", request=GetPriceHistoryRequest,
        response=PriceHistory, cost="light", profiles={"research"},
        example={"symbol": "AAPL", "limit": 5})
    def get_price_history(req: GetPriceHistoryRequest, ctx: OpContext) -> str:
        '''Daily OHLCV history for one symbol (local data). ...'''

Every adapter runs ops through ``invoke`` (context binding + the runtime
``pit`` policy check, ``enforce_pit``).

From the registry are generated: the MCP tools (``ops.mcp``: name,
docstring and input schema), the daemon's admission class / timeout /
cache policy (``alpha_engine.daemon``, ``result_cache``), the shim's
never-retry set (via ``/health``), the ``alpha-engine op`` CLI
(``ops.cli``) and the ``describe`` op.

Importing this module is light (pydantic only). ``load()`` imports the op
modules (``alpha_engine.ops.*``), whose heavy dependencies stay lazy.
"""
from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from .ontology import (PROFILES, AsOf, CostClass, ErrorKind, OpError,
                       PitPolicy, Request, Response, fail)

#: default per-class timeouts (seconds); ``config.yaml daemon.timeouts_s``
#: and ``ALPHA_ENGINE_DAEMON_TIMEOUT_<CLS>_S`` override the class values,
#: an op's own ``timeout_s`` overrides its class.
CLASS_TIMEOUTS = {"light": 120.0, "heavy": 300.0, "write": 3600.0}


@dataclass(frozen=True)
class OpSpec:
    name: str
    fn: Callable[[Any, "OpContext"], str]
    request: type[Request]
    response: type | None
    description: str                 # the function docstring, verbatim
    cost: CostClass                  # admission class in the daemon
    cacheable: bool                  # result cache may store/serve it
    pit: PitPolicy                   # point-in-time policy (documented)
    profiles: frozenset[str]
    aliases: tuple[str, ...] = ()
    example: dict = field(default_factory=dict)
    timeout_s: float | None = None   # None: the class timeout
    artifacts: bool = False          # results name files on disk
    brief: str | None = None         # compact description (non-`all` lists)
    domain: str = ""

    # ------------------------------------------------------------ views
    @property
    def summary(self) -> str:
        """First sentence of the description (``describe``, CLI list)."""
        import re
        text = " ".join(self.description.split())
        m = re.search(r"(?<=[.!?])\s+(?=[A-Z])", text)
        if m and m.start() <= 200:
            return text[:m.start()]
        return text if len(text) <= 200 else text[:197] + "..."

    def short_description(self) -> str:
        return self.brief or self.description

    def params(self) -> list[dict]:
        """Ordered parameter table (name, type, default, required, doc)."""
        out = []
        for name, f in self.request.model_fields.items():
            ann = f.annotation
            out.append({
                "name": name,
                "type": _type_name(ann),
                "required": f.is_required(),
                "default": None if f.is_required() else f.default,
                "description": f.description or "",
            })
        return out

    def signature(self) -> inspect.Signature:
        """Python signature mirroring the request model (tool schema)."""
        params = []
        for name, f in self.request.model_fields.items():
            params.append(inspect.Parameter(
                name, inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=(inspect.Parameter.empty if f.is_required()
                         else f.default),
                annotation=f.annotation))
        return inspect.Signature(params, return_annotation=str)

    def timeout(self, class_timeouts: dict | None = None) -> float:
        if self.timeout_s is not None:
            return float(self.timeout_s)
        ct = class_timeouts or CLASS_TIMEOUTS
        return float(ct.get(self.cost, CLASS_TIMEOUTS[self.cost]))


def _type_name(ann: Any) -> str:
    s = getattr(ann, "__name__", None)
    if s and not getattr(ann, "__args__", None):
        return s
    return str(ann).replace("typing.", "")


_OPS: dict[str, OpSpec] = {}
_ALIASES: dict[str, str] = {}


def op(name: str, *, request: type[Request], response: type | None = None,
       cost: CostClass = "heavy", cacheable: bool = True,
       pit: PitPolicy = "none", profiles: set[str] | frozenset[str] = (
           frozenset({"research"})), aliases: tuple[str, ...] = (),
       example: dict | None = None, timeout_s: float | None = None,
       artifacts: bool = False, brief: str | None = None):
    """Register an op function (see module doc)."""
    bad = set(profiles) - set(PROFILES)
    if bad:
        raise ValueError(f"{name}: unknown profiles {sorted(bad)}")
    if cost not in CLASS_TIMEOUTS:
        raise ValueError(f"{name}: unknown cost class {cost!r}")
    if cost == "write" and cacheable:
        raise ValueError(f"{name}: write ops are never cacheable")

    def deco(fn: Callable[[Any, OpContext], str]
             ) -> Callable[[Any, OpContext], str]:
        if name in _OPS and _OPS[name].fn is not fn:
            raise ValueError(f"op {name!r} registered twice")
        if len(inspect.signature(fn).parameters) != 2:
            raise TypeError(f"op {name!r} must take (req, ctx: OpContext)")
        doc = fn.__doc__ or ""
        spec = OpSpec(
            name=name, fn=fn, request=request, response=response,
            description=doc, cost=cost, cacheable=cacheable, pit=pit,
            profiles=frozenset(profiles), aliases=tuple(aliases),
            example=dict(example or {}), timeout_s=timeout_s,
            artifacts=artifacts, brief=brief,
            domain=fn.__module__.rsplit(".", 1)[-1])
        _OPS[name] = spec
        for a in spec.aliases:
            _ALIASES[a] = name
        return fn
    return deco


_LOADED = False


def load() -> dict[str, OpSpec]:
    """Import every op module (idempotent) and return the registry."""
    global _LOADED
    if not _LOADED:
        from .. import ops  # noqa: F401 - registers on import
        ops.load_all()
        _LOADED = True
    return _OPS


def all_ops() -> list[OpSpec]:
    return list(load().values())


def get(name: str) -> OpSpec | None:
    reg = load()
    return reg.get(name) or reg.get(_ALIASES.get(name, ""))


def names(profile: str | None = None) -> list[str]:
    allowed = parse_profile(profile)
    return [s.name for s in all_ops()
            if allowed is None or s.profiles & allowed]


def parse_profile(value: str | None) -> frozenset[str] | None:
    """``all`` / empty -> None (no filter); else a set of profiles.
    Unknown names raise ValueError."""
    raw = [p.strip().lower() for p in str(value or "").split(",")
           if p.strip()]
    if not raw or "all" in raw:
        return None
    bad = [p for p in raw if p not in PROFILES]
    if bad:
        raise ValueError(f"unknown profile(s) {bad}; use all or "
                         f"{'|'.join(PROFILES)} (comma-combinable)")
    return frozenset(raw)


def cost_class(name: str) -> str:
    """Admission class; unknown names are isolated as heavy."""
    s = get(name)
    return s.cost if s is not None else "heavy"


def write_ops() -> frozenset[str]:
    return frozenset(s.name for s in all_ops() if s.cost == "write")


def build_request(spec: OpSpec, args: dict) -> Request:
    return spec.request.model_validate(dict(args or {}))


# ------------------------------------------------------------- context
@dataclass(frozen=True)
class OpContext:
    """Everything an op may read besides its request, built once per call
    by the shell adapter: the frozen configuration and the ``AsOf``
    (pinned snapshot + its data end = "today")."""
    cfg: Mapping[str, Any]
    as_of: AsOf | None
    op: str = ""


#: shell hook building an OpContext for a spec (``alpha_engine.ops``
#: installs it: load_config + store.resolve_as_of); core stays I/O-free
_CONTEXT_FACTORY: Callable[[OpSpec], OpContext] | None = None
#: shell hook binding the context for the call's reads (store.reading)
_BINDER: Callable[[OpContext], Any] | None = None


def set_context_factory(factory: Callable[[OpSpec], OpContext],
                        binder: Callable[[OpContext], Any] | None = None
                        ) -> None:
    global _CONTEXT_FACTORY, _BINDER
    _CONTEXT_FACTORY, _BINDER = factory, binder


def make_context(spec: OpSpec) -> OpContext:
    load()
    if _CONTEXT_FACTORY is None:
        raise RuntimeError("no op context factory installed")
    return _CONTEXT_FACTORY(spec)


def invoke(spec: OpSpec, req: Request, ctx: OpContext | None = None) -> str:
    """Run one op: bind its context (config + AsOf), call it, then enforce
    its declared ``pit`` policy on the answer. Raises ``OpError``."""
    import contextlib
    ctx = ctx if ctx is not None else make_context(spec)
    bind = _BINDER(ctx) if _BINDER is not None else contextlib.nullcontext()
    with bind:
        text = spec.fn(req, ctx)
    return enforce_pit(spec, req, text)


def call(name: str, args: dict | None = None,
         ctx: OpContext | None = None) -> str:
    """Validate ``args`` and run op ``name``; returns the answer text or
    raises ``OpError`` (pydantic ``ValidationError`` on bad arguments)."""
    spec = get(name)
    if spec is None:
        raise OpError("not_found", f"unknown op {name!r}")
    return invoke(spec, build_request(spec, args or {}), ctx)


# ----------------------------------------------------------- PIT policy
_PIT_BASES = frozenset({"sp500-pit"})
FALLBACK_WARNING = ("PIT intervals do not cover this date; the answer uses "
                    "a non-PIT basis -- do not use it for historical "
                    "backtests.")


def _bases(doc: Any, depth: int = 0) -> list[str]:
    """``universe_basis`` stamps of an answer (top level + nested)."""
    out: list[str] = []
    if depth > 3:
        return out
    if isinstance(doc, dict):
        v = doc.get("universe_basis")
        if isinstance(v, str):
            out.append(v)
        for x in doc.values():
            if isinstance(x, (dict, list)):
                out += _bases(x, depth + 1)
    elif isinstance(doc, list):
        for x in doc[:50]:
            out += _bases(x, depth + 1)
    return out


def enforce_pit(spec: OpSpec, req: Request, text: str) -> str:
    """Runtime check of the op's declared ``pit`` policy on a successful
    answer (errors pass through untouched):

    * ``required`` -- unless the caller explicitly asked for
      ``universe_basis="snapshot"`` every stamped basis must be
      ``sp500-pit``, and an op with a ``universe_basis`` parameter must
      stamp one; a snapshot request must be stamped ``snapshot``
      (survivorship disclosure). A violation is an internal error, never
      a silently non-PIT number.
    * ``fallback_with_warning`` -- a non-PIT basis must carry ``warning``
      (added when an op forgot it).
    * ``none`` -- no check.
    """
    if spec.pit == "none" or not isinstance(text, str) \
            or not text.lstrip().startswith("{"):
        return text
    try:
        doc = json.loads(text)
    except ValueError:
        return text
    if not isinstance(doc, dict) or "error" in doc:
        return text
    bases = _bases(doc)
    if spec.pit == "required":
        asked = getattr(req, "universe_basis", None)
        if asked == "snapshot":
            bad = [b for b in bases if b != "snapshot"]
            if bad or not bases:
                raise fail(ErrorKind.INTERNAL,
                           f"{spec.name}: PIT policy violation: snapshot "
                           f"basis requested, answer stamped {bases or None}")
            return text
        bad = [b for b in bases if b not in _PIT_BASES]
        if bad or (asked is not None and not bases):
            raise fail(ErrorKind.INTERNAL,
                       f"{spec.name}: PIT policy violation: point-in-time "
                       f"required, answer stamped {bases or None}")
        return text
    if spec.pit == "fallback_with_warning":
        if any(b not in _PIT_BASES for b in bases) and not doc.get("warning"):
            doc["warning"] = FALLBACK_WARNING
            return json.dumps(doc, default=str)
    return text


def validate_response(spec: OpSpec, text: str) -> Any:
    """Parse a successful answer against the op's response model."""
    import json
    doc = json.loads(text)
    if spec.response is None:
        return doc
    return spec.response.model_validate(doc)


__all__ = ["OpSpec", "op", "load", "all_ops", "get", "names",
           "parse_profile", "cost_class", "write_ops", "call", "invoke",
           "OpContext", "make_context",
           "set_context_factory", "enforce_pit",
           "build_request", "validate_response", "CLASS_TIMEOUTS",
           "Response"]
