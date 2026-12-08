"""Functional-core boundary (v2 P3, plan §3.3): pure modules import no
I/O modules, never load the configuration, and never read the wall clock;
op adapters take the frozen config from their ``OpContext`` instead of
calling ``load_config()``. Static (AST) check, import-linter style."""
from __future__ import annotations

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "src" / "alpha_engine"

#: the functional core: pure computation on explicit inputs
PURE = (sorted((PKG / "core").glob("*.py"))
        + sorted((PKG / "factors").glob("*.py"))
        + [PKG / f for f in ("indicators.py", "attribution.py",
                             "risk_model.py", "kb_hashing.py",
                             "backtest/metrics.py", "backtest/engine.py")])

#: shell / I/O modules (and third-party I/O) the core must not import
IO_MODULES = {
    "config", "store", "catalog", "datasets", "dataset_manifest",
    "universe", "ingest", "ingest_lse", "factors_ingest", "extdata",
    "telemetry", "daemon", "daemon_worker", "daemon_preload", "mcp_shim",
    "mcp_server", "sql_sandbox", "result_cache", "perf", "cli",
    "spark_bridge", "factor_lab", "viz", "refresh_contract",
    "knowledge_commit",
    "duckdb", "requests", "yfinance", "subprocess", "socket", "urllib",
    "httpx", "shutil", "sqlite3",
}
FORBIDDEN_NAMES = {"load_config", "resolve_config", "data_dir"}
#: wall-clock reads (attribute chains ending like this)
CLOCK = {("date", "today"), ("datetime", "now"), ("datetime", "today"),
         ("datetime", "utcnow"), ("Timestamp", "now"),
         ("Timestamp", "today"), ("time", "time")}

#: op adapters (every op takes its config from the OpContext) and the viz
#: package (cfg passed in explicitly at the facade boundary)
ADAPTERS = ([p for p in sorted((PKG / "ops").glob("*.py"))
             if p.name != "__init__.py"]          # the shell's context factory
            + sorted((PKG / "viz").rglob("*.py")))


def _imported(node) -> list[str]:
    if isinstance(node, ast.Import):
        return [a.name for a in node.names]
    if isinstance(node, ast.ImportFrom):
        mod = node.module or ""
        if node.level:   # relative: `from ..config import x` / `from . import store`
            return [mod] if mod else [a.name for a in node.names]
        return [mod]
    return []


def _violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    out = []
    for node in ast.walk(tree):
        for mod in _imported(node):
            parts = set(mod.split("."))
            hit = parts & IO_MODULES
            if hit:
                out.append(f"{path.name}:{node.lineno} imports {mod}")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            out.append(f"{path.name}:{node.lineno} uses {node.id}")
        if isinstance(node, ast.Attribute) and isinstance(
                node.value, (ast.Name, ast.Attribute)):
            base = node.value.id if isinstance(node.value, ast.Name) \
                else node.value.attr
            if (base, node.attr) in CLOCK:
                out.append(f"{path.name}:{node.lineno} reads the clock "
                           f"({base}.{node.attr})")
    return out


def test_functional_core_is_pure():
    assert len(PURE) > 8
    bad = [v for p in PURE for v in _violations(p)]
    assert bad == []


def test_op_adapters_take_config_from_context():
    bad = []
    for p in ADAPTERS:
        tree = ast.parse(p.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(
                    node.func, "id", getattr(node.func, "attr", "")) \
                    == "load_config":
                bad.append(f"{p.name}:{node.lineno}")
    assert bad == []
