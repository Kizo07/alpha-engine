"""MCP adapter: FastMCP tools generated from the ``@op`` registry, error
rendering and tool profiles.

* **Tools**: one FastMCP tool per op, named after it, with the op's
  docstring as the description and a Python signature mirroring the
  request model (so ``tools/list`` input schemas are exactly what the
  hand-written tool functions produced; output schema = ``str`` wrapped).
* **Errors**: an op raises ``OpError``. Its historical wire shape is kept:
  ``text`` / ``json`` errors are returned as the tool's string answer,
  ``raise`` errors become a ``ValueError`` with the same message (FastMCP
  renders ``Error calling tool 'x': ...``, ``isError``). Every error
  answer additionally carries ``_meta.alpha_engine.error_kind`` (raised
  ones get it from ``telemetry`` when it turns the exception into the
  ``isError`` result), so agents can branch without parsing text.
* **Profiles**: ``ALPHA_ENGINE_PROFILE=all|research|spark|admin``
  (comma-combinable; ``X-AE-Profile`` header through the daemon, which the
  stdio shim forwards from its env). Non-``all`` profiles list only their
  ops, with the compact ``brief`` descriptions, and refuse other tools as
  unknown. ``all`` (default) is the historical full surface.
"""
from __future__ import annotations

import os
import sys

from ..core import registry
from ..core.ontology import ErrorKind, OpError

ENV_PROFILE = "ALPHA_ENGINE_PROFILE"
HEADER_PROFILE = "x-ae-profile"
META_KEY = "alpha_engine"


class OpValueError(ValueError):
    """A ``raise``-rendered op error (message unchanged) with its kind."""

    def __init__(self, message: str = "", error_kind: str | None = None):
        super().__init__(message)
        self.error_kind = error_kind


def error_result(err: OpError):
    """ToolResult identical to returning ``err.text`` from a ``-> str``
    tool, plus ``_meta.alpha_engine.error_kind``."""
    from fastmcp.tools import ToolResult
    from mcp.types import TextContent
    return ToolResult(
        content=[TextContent(type="text", text=err.text)],
        structured_content={"result": err.text},
        meta={"fastmcp": {"wrap_result": True},
              META_KEY: {"error_kind": err.kind.value}})


def run_text(spec: registry.OpSpec, kwargs: dict) -> str:
    """Python-call rendering of an op: the text answer (errors included,
    as their historical strings); ``raise`` errors raise ValueError."""
    req = spec.request.model_validate(kwargs)
    try:
        return registry.invoke(spec, req)
    except OpError as e:
        if e.render == "raise":
            raise OpValueError(e.message, e.kind.value) from None
        return e.text


def tool_function(spec: registry.OpSpec):
    """Function FastMCP turns into the op's tool (schema from signature)."""
    def tool(**kwargs):
        req = spec.request.model_validate(kwargs)
        try:
            return registry.invoke(spec, req)
        except OpError as e:
            if e.render == "raise":
                raise OpValueError(e.message, e.kind.value) from None
            return error_result(e)

    sig = spec.signature()
    tool.__signature__ = sig
    tool.__annotations__ = {**{p.name: p.annotation
                               for p in sig.parameters.values()},
                            "return": str}
    tool.__name__ = tool.__qualname__ = spec.name
    tool.__doc__ = spec.description
    tool.__module__ = spec.fn.__module__
    return tool


def register_ops(mcp) -> list[str]:
    """Register every op as a FastMCP tool (registry order)."""
    names = []
    for spec in registry.all_ops():
        mcp.tool(name=spec.name)(tool_function(spec))
        names.append(spec.name)
    return names


# ------------------------------------------------------------- profiles
def requested_profile() -> frozenset[str] | None:
    """Profile set of the current request (None = all). Daemon (HTTP)
    requests use only the ``X-AE-Profile`` header -- never the daemon's
    own environment, which belongs to whichever shim spawned it; an
    in-process server uses ``ALPHA_ENGINE_PROFILE``. Invalid values fall
    back to ``all`` (with a warning on stderr)."""
    from ..telemetry import _http_headers
    headers = _http_headers()
    raw = headers.get(HEADER_PROFILE, "") if headers else \
        os.environ.get(ENV_PROFILE, "")
    try:
        return registry.parse_profile(raw)
    except ValueError as e:
        _warn(f"{e}; serving profile 'all'")
        return None


_WARNED: set[str] = set()


def _warn(msg: str) -> None:
    if msg in _WARNED:
        return
    _WARNED.add(msg)
    try:
        sys.stderr.write(f"alpha_engine: {msg}\n")
    except Exception:  # noqa: BLE001
        pass


def profile_tools(tools, profile: frozenset[str] | None):
    """Filter (and compact) a tools/list answer for `profile`.

    Non-``all`` profiles list only their ops, with the op's ``brief``
    description, and without the output schema (every tool's is the same
    ``{"result": string}`` wrapper; calls still return that structured
    content) -- ~30 % of the listing for agents that only read text."""
    if profile is None:
        return tools
    out = []
    for t in tools:
        spec = registry.get(t.name)
        if spec is None or not (spec.profiles & profile):
            continue
        out.append(t.model_copy(update={
            "description": spec.brief or t.description,
            "output_schema": None}))
    return out


def make_profile_middleware():
    from fastmcp.exceptions import NotFoundError
    from fastmcp.server.middleware import Middleware

    class ProfileFilter(Middleware):
        async def on_list_tools(self, context, call_next):
            tools = await call_next(context)
            return profile_tools(tools, requested_profile())

        async def on_call_tool(self, context, call_next):
            prof = requested_profile()
            if prof is not None:
                name = str(context.message.name)
                spec = registry.get(name)
                if spec is None or spec.name != name or \
                        not (spec.profiles & prof):
                    raise NotFoundError(f"Unknown tool: {name!r}")
            return await call_next(context)

    return ProfileFilter()


def build_server(mcp) -> None:
    """Assemble the FastMCP server: telemetry (outermost), profiles, then
    every op as a tool."""
    from ..telemetry import install as install_telemetry
    install_telemetry(mcp)
    mcp.add_middleware(make_profile_middleware())
    register_ops(mcp)


__all__ = ["build_server", "register_ops", "tool_function", "run_text",
           "error_result", "requested_profile", "profile_tools",
           "OpValueError", "ENV_PROFILE", "HEADER_PROFILE", "ErrorKind"]
