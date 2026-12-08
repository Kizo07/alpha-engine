from __future__ import annotations

# `python -m alpha_engine.mcp_server` (every MCP consumer's stdio command) is
# a light stdio proxy to the shared daemon since v2 P1b. The shim is decided
# BEFORE any heavy import below; it returns False only for
# ALPHA_ENGINE_MCP_MODE=inprocess or an unreachable daemon, and then this
# module serves in-process exactly as before (see mcp_shim.py).
if __name__ == "__main__":
    from alpha_engine.mcp_shim import main as _shim_main

    if _shim_main():
        raise SystemExit(0)

# Bound BLAS/OpenMP/numba/polars pools before numpy & co. are imported
# (F15: tens of agent processes share the machine).
from .perf import apply_thread_env as _apply_thread_env

_apply_thread_env()

from fastmcp import FastMCP  # noqa: E402

from .ops.mcp import build_server, run_text  # noqa: E402

# The MCP server is assembled from the op registry (v2 P2): every tool is
# an `@op` in alpha_engine.ops.<domain> (typed request in core/ontology.py);
# ops.mcp generates the FastMCP tools, error rendering and profiles.
# Heavy libraries (plotly/kaleido, cvxpy/skfolio,
# scikit-learn, yfinance, numba kernels) are imported inside the op bodies
# so `import alpha_engine.mcp_server` stays light for every agent process.

mcp = FastMCP(
    "alpha_engine",
    instructions=(
        "Alpha engine for US public equities: local market data (parquet/duckdb), "
        "backtesting (numba engine), and portfolio optimization (cvxpy/skfolio). "
        "Always call engine_status first to see what data is available locally."
    ),
)

# telemetry (ops.jsonl, snapshot pin) -> profile filter -> generated tools
build_server(mcp)


def __getattr__(name: str):
    """`alpha_engine.mcp_server.<tool>(...)` keeps working for scripts:
    the op called with the tool's parameters (positional or keyword),
    answer text returned (historical error strings included; contract
    errors raise ValueError)."""
    from .core import registry
    spec = registry.get(name)
    if spec is None or spec.name != name:
        raise AttributeError(name)

    fields = list(spec.request.model_fields)

    def call(*args, **kwargs):
        if len(args) > len(fields):
            raise TypeError(f"{name}() takes at most {len(fields)} "
                            f"positional arguments ({len(args)} given)")
        return run_text(spec, {**dict(zip(fields, args)), **kwargs})
    call.__name__ = name
    call.__doc__ = spec.description
    return call


if __name__ == "__main__":
    mcp.run()
