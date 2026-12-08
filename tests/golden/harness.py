"""Golden-parity harness: run cases, normalise outputs, compare with tolerances.

Moving parts
------------
* **Frozen data** -- ``<repo>/data_golden`` is a btrfs reflink copy of the
  store (gitignored) holding one frozen *snapshot* (``data_golden/current``
  -> ``snapshots/<id>``: reflinked parquet + its own ``catalog.duckdb``
  whose views point at that snapshot's parquet + mmapped panels). Readers
  only ever see the snapshot, never the worktree's live ``data/``, so the
  corpus is hermetic. Freeze it once with::

      ALPHA_ENGINE_DATA_DIR=data_golden .venv/bin/alpha-engine build --skip-ingest

  Every case runs against a *fresh* reflink clone of ``data_golden`` under
  ``<repo>/.golden_scratch/`` (``ALPHA_ENGINE_DATA_DIR`` points there), so
  ``data_golden`` is never written and cases cannot leak state (reports,
  chart PNGs, storage-budget totals) into one another.
* **Frozen clock** -- every case body runs inside
  ``time_machine.travel(FROZEN_AT, tick=False)`` with ``TZ=America/Chicago``;
  CLI cases run through ``frozen_cli.py`` which applies the same freeze in the
  child process.
* **Surfaces** -- ``mcp`` (FastMCP in-memory client, so argument validation,
  schemas and serialisation are exercised), ``mcp_meta`` (``tools/list``),
  both optionally through the production path instead: ``GOLDEN_VIA=daemon``
  runs every MCP case as a stdio client of ``python -m
  alpha_engine.mcp_server`` (the shim) -> a frozen-clock ``alpha-engined``
  (``frozen_daemon.py``) serving the per-case data clone; figure spies run
  inside the daemon / its forked workers and stream their captures back
  through ``GOLDEN_CAPTURE_DIR``,
  ``cli`` (subprocess), ``lib`` (library imports used by other projects).
  Figures are recorded as plotly figure JSON (via spies on
  ``viz.save_figure`` / ``viz.assemble_report``), never PNG pixels.

Normaliser (documented contract)
--------------------------------
* Paths: the per-case data clone -> ``<DATA>``, the scratch root ->
  ``<SCRATCH>``, the repo root -> ``<ROOT>``, interpreter prefixes ->
  ``<PREFIX>``, ``$HOME`` -> ``<HOME>``, ``/tmp/alpha-charts-<uid>`` ->
  ``<CHART_TMP>`` (applied to every string, including inside JSON text).
* Volatile keys (``VOLATILE_KEYS``, e.g. ``build_seconds``) -> ``"<volatile>"``.
  Generation timestamps need no masking: the clock is frozen.
* Floats keep full precision (``repr`` round-trip); NaN/+-inf become the
  strings ``"NaN"``/``"Infinity"``/``"-Infinity"``; dict keys are sorted on
  write.
* Tool text that parses as JSON is stored parsed. CLI stdout is split into
  plain lines and embedded JSON blocks.
* Arrays from figures / library objects longer than ``DIGEST_MIN`` become a
  digest ``{"__digest__": ..., n, head, tail, sample, sum, min, max,
  n_null}`` to keep the corpus small; short arrays are stored verbatim.

Comparison
----------
Recursive, path-addressed (``result.content.0.metrics.cagr``). Numbers are
compared with ``|a-b| <= max(abs, rel*max(|a|,|b|))`` (default rel 1e-9 /
abs 1e-12; overrides in ``tolerances.yaml``). Strings that differ only in
embedded numbers compare those numbers with the same tolerance. Mismatches
under an *approved* entry of ``INTENDED_DIFFS.yaml`` are reported as
``intended`` (non-failing) -- or, if the entry carries ``expected``, the
actual value must match that override instead. Mismatches under an
unapproved entry fail as ``pending-approval``.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import fnmatch
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = ROOT / "tests" / "golden"
CORPUS_DIR = GOLDEN_DIR / "corpus"
DATA_GOLDEN = ROOT / "data_golden"
SCRATCH_BASE = ROOT / ".golden_scratch"
FROZEN_CLI = GOLDEN_DIR / "frozen_cli.py"
TOLERANCES_FILE = GOLDEN_DIR / "tolerances.yaml"
INTENDED_FILE = GOLDEN_DIR / "INTENDED_DIFFS.yaml"

FROZEN_AT = "2026-11-17T12:00:00-06:00"
FROZEN_TZ = "America/Chicago"
DATA_DIR_ENV = "ALPHA_ENGINE_DATA_DIR"

DIGEST_MIN = 64          # arrays longer than this are digested
VOLATILE_KEYS = frozenset({"build_seconds"})

DEFAULT_REL = 1e-9
DEFAULT_ABS = 1e-12


# --------------------------------------------------------------------- env
def env_name() -> str:
    """Corpus env label: GOLDEN_ENV override, else uv (.venv) / conda."""
    forced = os.environ.get("GOLDEN_ENV", "").strip()
    if forced:
        return forced
    prefix = Path(sys.prefix).resolve()
    if prefix == (ROOT / ".venv").resolve():
        return "uv"
    if "anaconda" in str(prefix) or "conda" in str(prefix):
        return "conda"
    return "other"


def env_versions() -> dict:
    import importlib.metadata as md
    out = {"python": sys.version.split()[0]}
    for p in ("fastmcp", "mcp", "plotly", "kaleido", "skfolio", "pandas",
              "numpy", "vectorbt", "numba", "scikit-learn", "cvxpy",
              "PyPortfolioOpt", "duckdb", "polars", "scipy", "pyarrow",
              "pydantic", "statsmodels"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def prepare_process() -> None:
    """Process-wide determinism knobs (idempotent)."""
    os.environ["TZ"] = FROZEN_TZ
    time.tzset()
    for name in ("fastmcp", "mcp", "FastMCP", "numba", "py.warnings"):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    import warnings
    warnings.filterwarnings("ignore")


def frozen_instant() -> datetime:
    return datetime.fromisoformat(FROZEN_AT)


@contextlib.contextmanager
def frozen_clock():
    import time_machine
    with time_machine.travel(frozen_instant(), tick=False):
        yield


# --------------------------------------------------------------- workspace
def golden_snapshot_ready() -> bool:
    """data_golden/current resolves to a complete snapshot (manifest)."""
    cur = DATA_GOLDEN / "current"
    return cur.is_symlink() and (cur / "manifest.json").is_file() \
        and not (cur / ".building").exists()


class Workspace:
    """Per-process scratch root; `reset()` gives a fresh reflink data clone."""

    def __init__(self, tag: str):
        if not golden_snapshot_ready():
            raise RuntimeError(
                f"{DATA_GOLDEN} has no frozen snapshot; create the copy with "
                f"`cp -a --reflink=always data data_golden` (if missing) and "
                f"freeze it with `ALPHA_ENGINE_DATA_DIR=data_golden "
                f".venv/bin/alpha-engine build --skip-ingest`")
        self.root = SCRATCH_BASE / f"{tag}-{os.getpid()}"
        self.data = self.root / "data"
        self.tmp = self.root / "tmp"

    def reset(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True)
        subprocess.run(["cp", "-a", "--reflink=always", str(DATA_GOLDEN),
                        str(self.data)], check=True)
        self.tmp.mkdir()
        os.environ[DATA_DIR_ENV] = str(self.data)

    def close(self) -> None:
        stop_daemon()
        shutil.rmtree(self.root, ignore_errors=True)
        os.environ.pop(DATA_DIR_ENV, None)


# ------------------------------------------------------------ daemon mode
VIA_ENV = "GOLDEN_VIA"


def via() -> str:
    """``inprocess`` (default) or ``daemon`` (shim -> frozen alpha-engined)."""
    v = os.environ.get(VIA_ENV, "").strip().lower() or "inprocess"
    if v not in ("inprocess", "daemon"):
        raise ValueError(f"{VIA_ENV} must be inprocess|daemon, got {v!r}")
    return v


class GoldenDaemon:
    """One frozen-clock daemon per harness process, serving `ws.data` (the
    path is stable across cases; each case re-clones the data under it)."""

    def __init__(self):
        self.proc: subprocess.Popen | None = None
        tag = f"golden-{os.getpid()}"
        base = Path(os.environ.get("XDG_RUNTIME_DIR") or "/tmp") / \
            "alpha-engine-golden"
        base.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.sock = str(base / f"{tag}.sock")
        self.capture = SCRATCH_BASE / f"{tag}-capture"
        self.log = SCRATCH_BASE / f"{tag}-daemon.log"

    def env(self, ws: "Workspace") -> dict:
        env = dict(os.environ)
        pp = [str(ROOT / "src"), str(ROOT / "tests")] + \
            [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
        env.update({DATA_DIR_ENV: str(ws.data), "TZ": FROZEN_TZ,
                    "PYTHONHASHSEED": "0", "PYTHONWARNINGS": "ignore",
                    "PYTHONPATH": os.pathsep.join(dict.fromkeys(pp)),
                    "ALPHA_ENGINE_DAEMON_SOCKET": self.sock,
                    "ALPHA_ENGINE_DAEMON_AUTOSTART": "off",
                    "ALPHA_ENGINE_MCP_MODE": "proxy",
                    "ALPHA_ENGINE_DAEMON_PRELOAD": "golden.frozen_daemon",
                    "GOLDEN_CAPTURE_DIR": str(self.capture)})
        return env

    def ensure(self, ws: "Workspace") -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        self.capture.mkdir(parents=True, exist_ok=True)
        with open(self.log, "ab") as log:
            self.proc = subprocess.Popen(
                [sys.executable, str(GOLDEN_DIR / "frozen_daemon.py"), "serve",
                 "--socket", self.sock], cwd=str(ROOT), env=self.env(ws),
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        sys.path.insert(0, str(ROOT / "src"))
        from alpha_engine import mcp_shim
        ep = mcp_shim.Endpoint("uds", path=self.sock)
        if mcp_shim.wait_healthy(ep, 180) is None:
            self.stop()
            raise RuntimeError(f"golden daemon did not start; see {self.log}")

    def stop(self) -> None:
        if self.proc is not None:
            import signal as _signal
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.proc.pid, _signal.SIGTERM)
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, _signal.SIGKILL)
                self.proc.wait(10)
            self.proc = None
        shutil.rmtree(self.capture, ignore_errors=True)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.sock)

    def take_capture(self) -> dict:
        """Spy events streamed by the daemon / its workers for one call."""
        out: dict = {}
        events = []
        for f in sorted(self.capture.glob("*.jsonl")):
            for line in f.read_text().splitlines():
                if line.strip():
                    events.append(json.loads(line))
            f.unlink()
        events.sort(key=lambda e: (e["t"], e["seq"]))
        for e in events:
            out.setdefault(e["kind"], []).append(e["rec"])
        return out


_DAEMON: GoldenDaemon | None = None


def golden_daemon() -> GoldenDaemon:
    global _DAEMON
    if _DAEMON is None:
        _DAEMON = GoldenDaemon()
    return _DAEMON


def stop_daemon() -> None:
    global _DAEMON
    if _DAEMON is not None:
        _DAEMON.stop()
        _DAEMON = None


# ------------------------------------------------------------- normaliser
_CHART_TMP_RE = re.compile(r"/tmp/alpha-charts-\d+")


class Normaliser:
    def __init__(self, ws: Workspace | None):
        repl: list[tuple[str, str]] = []
        if ws is not None:
            repl += [(str(ws.data), "<DATA>"), (str(ws.root), "<SCRATCH>")]
        for pfx in {sys.prefix, sys.base_prefix, sys.exec_prefix}:
            repl.append((str(Path(pfx)), "<PREFIX>"))
        repl += [(str(ROOT), "<ROOT>"), (str(Path.home()), "<HOME>")]
        # longest first so nested paths map to the most specific token
        self.repl = sorted(set(repl), key=lambda kv: -len(kv[0]))

    def text(self, s: str) -> str:
        for old, new in self.repl:
            if old and old in s:
                s = s.replace(old, new)
        return _CHART_TMP_RE.sub("<CHART_TMP>", s)

    def value(self, v: Any, key: str | None = None) -> Any:
        if key in VOLATILE_KEYS:
            return "<volatile>"
        if isinstance(v, dict):
            return {str(k): self.value(x, str(k)) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [self.value(x) for x in v]
        if isinstance(v, bool) or v is None:
            return v
        if isinstance(v, int):
            return v
        if isinstance(v, float):
            return _float(v)
        if isinstance(v, str):
            return self.text(v)
        return self.text(str(v))

    def tool_text(self, s: str) -> Any:
        s = self.text(s)
        try:
            parsed = json.loads(s)
        except (json.JSONDecodeError, ValueError):
            return s
        if isinstance(parsed, (dict, list)):
            return self.value(parsed)
        return s


def _float(x: float) -> Any:
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    return x


def _num_or_none(x: Any) -> float | None:
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    return None


def digest(seq: list) -> Any:
    """Compact, comparable stand-in for a long scalar array."""
    seq = list(seq)
    n = len(seq)
    if n <= DIGEST_MIN or any(isinstance(x, (list, dict)) for x in seq):
        return seq
    idx = sorted(set(np.linspace(0, n - 1, 17).round().astype(int).tolist()))
    nums = [_num_or_none(x) for x in seq]
    numeric = all(x is None or isinstance(x, (int, float))
                  for x in seq if not isinstance(x, bool)) and \
        any(v is not None for v in nums)
    out: dict = {"__digest__": "array", "n": n, "head": seq[:5],
                 "tail": seq[-5:], "sample": [seq[i] for i in idx]}
    if numeric:
        arr = np.array([np.nan if v is None else v for v in nums], dtype=float)
        finite = arr[np.isfinite(arr)]
        out.update({
            "sum": float(finite.sum()) if finite.size else None,
            "min": float(finite.min()) if finite.size else None,
            "max": float(finite.max()) if finite.size else None,
            "n_null": int((~np.isfinite(arr)).sum()),
        })
    return out


def _decode_plotly_arrays(obj: Any) -> Any:
    """plotly>=6 serialises numpy arrays as {dtype, bdata[, shape]}."""
    if isinstance(obj, dict):
        if "bdata" in obj and "dtype" in obj and len(obj) <= 3:
            arr = np.frombuffer(base64.b64decode(obj["bdata"]),
                                dtype=np.dtype(obj["dtype"]))
            if obj.get("shape"):
                shape = [int(s) for s in str(obj["shape"]).split(",")]
                arr = arr.reshape(shape)
            return arr.tolist()
        return {k: _decode_plotly_arrays(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_plotly_arrays(v) for v in obj]
    return obj


def _digest_tree(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _digest_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        inner = [_digest_tree(v) for v in obj]
        return digest(inner)
    return obj


def figure_json(fig) -> dict:
    return _digest_tree(_decode_plotly_arrays(json.loads(fig.to_json())))


def png_info(path) -> dict:
    p = Path(path)
    info: dict = {"exists": p.exists()}
    if not p.exists():
        return info
    try:
        from PIL import Image
        with Image.open(p) as im:
            info["size"] = list(im.size)
            info["text"] = {k: str(v) for k, v in im.info.items()
                            if str(k).startswith("QuantFlow")}
    except Exception as e:  # noqa: BLE001
        info["error"] = f"{type(e).__name__}: {e}"
    return info


def to_jsonable(obj: Any) -> Any:
    """Library return values -> JSON-able (pandas/numpy/plotly aware)."""
    import pandas as pd
    try:
        from plotly.basedatatypes import BaseFigure
    except Exception:  # noqa: BLE001
        BaseFigure = ()  # type: ignore[assignment]
    if BaseFigure and isinstance(obj, BaseFigure):
        return {"__figure__": figure_json(obj)}
    if isinstance(obj, pd.DataFrame):
        return {"__frame__": {
            "index": digest([to_jsonable(x) for x in obj.index.tolist()]),
            "columns": {str(c): digest([to_jsonable(x)
                                        for x in obj[c].tolist()])
                        for c in obj.columns}}}
    if isinstance(obj, pd.Series):
        return {"__series__": {
            "name": to_jsonable(obj.name),
            "index": digest([to_jsonable(x) for x in obj.index.tolist()]),
            "values": digest([to_jsonable(x) for x in obj.tolist()])}}
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return digest([to_jsonable(x) for x in obj.tolist()])
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(to_jsonable(v) for v in obj)
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return repr(obj)


# ------------------------------------------------------------------- spies
CAPTURE: dict = {"reports": [], "pngs": []}


_SINK: dict = {"dir": None, "seq": 0}


def _emit(kind: str, rec: dict) -> None:
    """Daemon mode: append one spy event to GOLDEN_CAPTURE_DIR/<pid>.jsonl."""
    if not _SINK["dir"]:
        return
    _SINK["seq"] += 1
    line = json.dumps({"t": time.monotonic(), "seq": _SINK["seq"],
                       "kind": kind, "rec": rec}, default=str)
    with open(Path(_SINK["dir"]) / f"{os.getpid()}.jsonl", "a") as fh:
        fh.write(line + "\n")


def install_spies(sink: str | None = None) -> None:
    """Record figure JSON at the two viz export choke points (`sink`: also
    stream each event to that directory -- daemon processes)."""
    from alpha_engine import viz
    if sink:
        _SINK["dir"] = sink
    if getattr(viz, "_golden_spied", False):
        return
    orig_save, orig_asm = viz.save_figure, viz.assemble_report

    def save_figure(fig, path, *a, **k):
        out = orig_save(fig, path, *a, **k)
        known = {r_id for r in CAPTURE["reports"] for r_id in r["_ids"]}
        rec = {
            "path": str(out),
            "figure": ("<same-as-report-figure>" if id(fig) in known
                       else figure_json(fig)),
            "png": png_info(out),
            "args": {"width": k.get("width", a[0] if a else None),
                     "height": k.get("height", a[1] if len(a) > 1 else None),
                     "caption_text": k.get("caption_text")},
        }
        CAPTURE["pngs"].append(rec)
        _emit("pngs", rec)
        return out

    def assemble_report(figs, out_path, title, meta=None, offline=False,
                        intro=None):
        out = orig_asm(figs, out_path, title, meta=meta, offline=offline,
                       intro=intro)
        rec = {
            "_ids": [id(f) for _, f in figs],
            "path": str(out), "title": title, "meta": to_jsonable(meta),
            "offline": offline, "intro": intro,
            "figures": [{"name": n, "figure": figure_json(f)}
                        for n, f in figs],
        }
        CAPTURE["reports"].append(rec)
        _emit("reports", {k: v for k, v in rec.items() if k != "_ids"})
        return out

    # the facade (MCP chart tools) and the render module (build_report)
    # both resolve the export choke points by attribute
    for mod in (viz, viz.render):
        mod.save_figure = save_figure
        mod.assemble_report = assemble_report
    viz._golden_spied = True


def _take_capture() -> dict:
    """Spy captures since the last call: this process's (lib cases) plus,
    with GOLDEN_VIA=daemon, those streamed by the daemon (MCP cases)."""
    remote = _DAEMON.take_capture() if _DAEMON is not None else {}
    out = _take_local_capture()
    for kind, recs in remote.items():
        out.setdefault(kind, []).extend(recs)
    return out


def _take_local_capture() -> dict:
    out = {}
    if CAPTURE["reports"]:
        out["reports"] = [{k: v for k, v in r.items() if k != "_ids"}
                          for r in CAPTURE["reports"]]
    if CAPTURE["pngs"]:
        out["pngs"] = list(CAPTURE["pngs"])
    CAPTURE["reports"].clear()
    CAPTURE["pngs"].clear()
    return out


# ------------------------------------------------------------------- cases
@dataclass(frozen=True)
class Case:
    id: str
    surface: str                 # mcp | mcp_meta | cli | lib
    target: str                  # tool name | argv[0] label | lib key
    args: Any = field(default_factory=dict)
    note: str = ""
    # dotted paths (relative to `result`) of lists whose order is not part
    # of the contract (e.g. SQL ties without a total ORDER BY); they are
    # sorted by canonical JSON before recording/comparison.
    unordered: tuple = ()


def _subst(v: Any, ws: Workspace) -> Any:
    if isinstance(v, str):
        return v.replace("{TMP}", str(ws.tmp)).replace("{DATA}", str(ws.data))
    if isinstance(v, dict):
        return {k: _subst(x, ws) for k, x in v.items()}
    if isinstance(v, list):
        return [_subst(x, ws) for x in v]
    return v


def _client(ws: Workspace | None = None):
    from fastmcp import Client
    if via() == "daemon":
        from fastmcp.client.transports import StdioTransport
        d = golden_daemon()
        d.ensure(ws)
        return Client(StdioTransport(
            command=sys.executable, args=["-m", "alpha_engine.mcp_server"],
            env=d.env(ws), cwd=str(ROOT)))
    from alpha_engine.mcp_server import mcp
    return Client(mcp)


async def _mcp_call(name: str, args: dict, ws: Workspace | None = None):
    async with _client(ws) as client:
        return await client.call_tool_mcp(name=name, arguments=args)


async def _mcp_list(ws: Workspace | None = None):
    async with _client(ws) as client:
        return await client.list_tools()


def _check_daemon_served(ws: Workspace, tool: str) -> None:
    """GOLDEN_VIA=daemon must not silently pass through the shim's
    in-process fallback: the daemon's ops.jsonl line says via=daemon."""
    if via() != "daemon":
        return
    log = Path(os.environ.get("ALPHA_ENGINE_OPS_LOG") or ws.data / "logs" / "ops.jsonl")
    recs = [json.loads(x) for x in log.read_text().splitlines() if x.strip()] \
        if log.exists() else []
    mine = [r for r in recs if r.get("tool") == tool]
    if not mine or mine[-1].get("via") != "daemon":
        raise RuntimeError(f"GOLDEN_VIA=daemon but {tool} was not served by "
                           "the daemon")


def _run_mcp(case: Case, ws: Workspace, norm: Normaliser) -> dict:
    res = asyncio.run(_mcp_call(case.target, _subst(case.args, ws), ws))
    _check_daemon_served(ws, case.target)
    texts = [c.text for c in res.content if getattr(c, "type", "") == "text"]
    content = [norm.tool_text(t) for t in texts]
    sc = res.structured_content
    if sc is None:
        structured: Any = None
    elif set(sc) == {"result"} and len(texts) == 1 and sc["result"] == texts[0]:
        structured = "<result-wraps-text>"
    else:
        structured = norm.value(sc)
    out = {"is_error": bool(res.is_error), "content": content,
           "structured": structured}
    out.update(norm.value(_take_capture()))
    return out


def _run_mcp_meta(case: Case, ws: Workspace, norm: Normaliser) -> dict:
    tools = asyncio.run(_mcp_list(ws))
    rows = []
    for t in sorted(tools, key=lambda t: t.name):
        rows.append({"name": t.name, "description": t.description,
                     "input_schema": t.input_schema,
                     "output_schema": t.output_schema,
                     "annotations": (t.annotations.model_dump(exclude_none=True)
                                     if t.annotations else None)})
    return {"n_tools": len(rows), "tools": norm.value(rows)}


def parse_stdout(s: str) -> list:
    """Plain lines, with embedded top-level JSON documents parsed."""
    lines = s.splitlines()
    out: list = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith(("{", "[")) and ln.strip() not in ("[]", "{}"):
            closer = "}" if ln.startswith("{") else "]"
            for j in range(i, len(lines)):
                if lines[j].startswith(closer) or (j == i and ln.rstrip().endswith(closer)):
                    try:
                        out.append({"json": json.loads("\n".join(lines[i:j + 1]))})
                        i = j + 1
                        break
                    except json.JSONDecodeError:
                        continue
            else:
                out.append(ln)
                i += 1
            continue
        out.append(ln)
        i += 1
    return out


def _run_cli(case: Case, ws: Workspace, norm: Normaliser) -> dict:
    env = dict(os.environ)
    env[DATA_DIR_ENV] = str(ws.data)
    env["TZ"] = FROZEN_TZ
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONWARNINGS"] = "ignore"
    pp = [str(ROOT / "src")] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(pp))
    argv = [sys.executable, str(FROZEN_CLI), *_subst(list(case.args), ws)]
    proc = subprocess.run(argv, cwd=str(ROOT), env=env, capture_output=True,
                          text=True, timeout=1200)
    stdout = norm.text(proc.stdout)
    return {"returncode": proc.returncode,
            "stdout": norm.value(parse_stdout(stdout)),
            "_stderr_tail": norm.text(proc.stderr[-2000:])}


def _run_lib(case: Case, ws: Workspace, norm: Normaliser) -> dict:
    from . import cases as _cases  # noqa: PLC0415
    fn: Callable = _cases.LIB[case.target]
    try:
        value = fn(ws, **_subst(case.args, ws))
        out = {"value": to_jsonable(value)}
    except Exception as e:  # noqa: BLE001 - error paths are recorded
        out = {"raised": type(e).__name__, "message": str(e)}
    out.update(_take_capture())
    return norm.value(out)


RUNNERS = {"mcp": _run_mcp, "mcp_meta": _run_mcp_meta, "cli": _run_cli,
           "lib": _run_lib}


def run_case(case: Case, ws: Workspace) -> dict:
    """Fresh data clone + frozen clock -> normalised record."""
    prepare_process()
    install_spies()
    _take_capture()
    ws.reset()
    norm = Normaliser(ws)
    t0 = time.perf_counter()
    with frozen_clock():
        result = RUNNERS[case.surface](case, ws, norm)
    elapsed = time.perf_counter() - t0
    for dotted in case.unordered:
        _sort_list_at(result, dotted.split("."))
    meta = {"env": env_name(), "elapsed_s": round(elapsed, 2)}
    if isinstance(result, dict) and "_stderr_tail" in result:
        meta["stderr_tail"] = result.pop("_stderr_tail")
    return {"case_id": case.id, "surface": case.surface,
            "target": case.target, "args": norm.value(case.args),
            "note": case.note, "result": result, "_meta": meta}


def _sort_list_at(node: Any, parts: list[str]) -> None:
    for p in parts[:-1]:
        node = node[int(p)] if isinstance(node, list) else node.get(p)
        if node is None:
            return
    key = parts[-1]
    seq = node[int(key)] if isinstance(node, list) else node.get(key)
    if isinstance(seq, list):
        seq.sort(key=lambda x: json.dumps(x, sort_keys=True))


def dumps(record: dict) -> str:
    return json.dumps(record, sort_keys=True, indent=1, ensure_ascii=False,
                      allow_nan=False) + "\n"


def corpus_path(env: str, case_id: str) -> Path:
    return CORPUS_DIR / env / f"{case_id}.json"


def load_record(env: str, case_id: str) -> dict | None:
    p = corpus_path(env, case_id)
    if not p.exists():
        return None
    return json.loads(p.read_text())


# -------------------------------------------------------------- comparison
@dataclass
class Diff:
    path: str
    kind: str
    expected: Any
    actual: Any
    status: str = "fail"          # fail | intended | pending-approval
    note: str = ""

    def short(self, width: int = 160) -> str:
        e = json.dumps(self.expected, default=str)[:width]
        a = json.dumps(self.actual, default=str)[:width]
        tag = "" if self.status == "fail" else f" [{self.status}: {self.note}]"
        return f"{self.path}: {self.kind}{tag}\n    expected {e}\n    actual   {a}"


def _load_yaml(p: Path) -> Any:
    import yaml
    if not p.exists():
        return None
    return yaml.safe_load(p.read_text())


def _globs(v: Any) -> list[str]:
    if v is None:
        return ["*"]
    return [v] if isinstance(v, str) else [str(x) for x in v]


class Rules:
    def __init__(self, tolerances: Any = None, intended: Any = None,
                 use_files: bool = True):
        if use_files:
            tolerances = tolerances if tolerances is not None else _load_yaml(TOLERANCES_FILE)
            intended = intended if intended is not None else _load_yaml(INTENDED_FILE)
        tolerances = tolerances or {}
        d = tolerances.get("default") or {}
        self.rel = float(d.get("rel", DEFAULT_REL))
        self.abs = float(d.get("abs", DEFAULT_ABS))
        self.tol_rules = list(tolerances.get("rules") or [])
        self.intended = list((intended or {}).get("diffs") or [])

    @staticmethod
    def _match(entry: dict, case_id: str, path: str) -> bool:
        return (any(fnmatch.fnmatchcase(case_id, g) for g in _globs(entry.get("case")))
                and any(fnmatch.fnmatchcase(path, g) for g in _globs(entry.get("field"))))

    def tol(self, case_id: str, path: str) -> tuple[float, float, bool]:
        for r in self.tol_rules:
            if self._match(r, case_id, path):
                return (float(r.get("rel", self.rel)), float(r.get("abs", self.abs)),
                        bool(r.get("ignore", False)))
        return self.rel, self.abs, False

    def intended_for(self, case_id: str, path: str) -> dict | None:
        for r in self.intended:
            if self._match(r, case_id, path):
                return r
        return None


_NUM_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _close(a: float, b: float, rel: float, abs_: float) -> bool:
    if a == b:
        return True
    if math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= max(abs_, rel * max(abs(a), abs(b)))


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def compare(expected: Any, actual: Any, case_id: str, rules: Rules,
            path: str = "result") -> list[Diff]:
    diffs: list[Diff] = []
    _cmp(expected, actual, case_id, rules, path, diffs, None)
    return diffs


def _cmp(e: Any, a: Any, case_id: str, rules: Rules, path: str,
         out: list[Diff], mode: dict | None) -> None:
    rel, abs_, ignore = rules.tol(case_id, path)
    if ignore:
        return
    entry = rules.intended_for(case_id, path)
    if entry is not None and mode is None:
        if entry.get("approved") is True and "expected" in entry:
            _cmp(entry["expected"], a, case_id, rules, path, out,
                 {"status": "fail", "note": "vs INTENDED_DIFFS expected",
                  "entry": entry})
            return
        mode = {"status": "intended" if entry.get("approved") is True
                else "pending-approval", "note": str(entry.get("id", "")),
                "entry": entry}

    def add(kind: str, ex: Any, ac: Any) -> None:
        d = Diff(path, kind, ex, ac)
        if mode is not None:
            d.status, d.note = mode["status"], mode["note"]
        out.append(d)

    if isinstance(e, dict) and isinstance(a, dict):
        for k in sorted(set(e) | set(a)):
            p = f"{path}.{k}"
            if k not in a:
                if not rules.tol(case_id, p)[2]:
                    _sub_add(out, rules, case_id, p, "missing", e[k], None, mode)
            elif k not in e:
                if not rules.tol(case_id, p)[2]:
                    _sub_add(out, rules, case_id, p, "extra", None, a[k], mode)
            else:
                _cmp(e[k], a[k], case_id, rules, p, out, mode)
        return
    if isinstance(e, list) and isinstance(a, list):
        if len(e) != len(a):
            add("length", len(e), len(a))
        for i, (x, y) in enumerate(zip(e, a)):
            _cmp(x, y, case_id, rules, f"{path}.{i}", out, mode)
        return
    if _is_num(e) and _is_num(a):
        if not _close(float(e), float(a), rel, abs_):
            add("number", e, a)
        return
    if isinstance(e, str) and isinstance(a, str):
        if e == a:
            return
        pe, pa = _NUM_RE.split(e), _NUM_RE.split(a)
        ne, na = _NUM_RE.findall(e), _NUM_RE.findall(a)
        if pe == pa and len(ne) == len(na) and all(
                _close(float(x), float(y), rel, abs_) for x, y in zip(ne, na)):
            return
        add("string", e, a)
        return
    if e != a or type(e) is not type(a) and not (_is_num(e) and _is_num(a)):
        add("type" if type(e) is not type(a) else "value", e, a)


def _sub_add(out, rules, case_id, path, kind, ex, ac, mode):
    entry = rules.intended_for(case_id, path) if mode is None else None
    d = Diff(path, kind, ex, ac)
    if mode is not None:
        d.status, d.note = mode["status"], mode["note"]
    elif entry is not None:
        d.status = "intended" if entry.get("approved") is True else "pending-approval"
        d.note = str(entry.get("id", ""))
    out.append(d)


def compare_records(expected: dict, actual: dict, rules: Rules) -> list[Diff]:
    """Compare two normalised records (case definition + result)."""
    case_id = expected["case_id"]
    diffs: list[Diff] = []
    if expected.get("args") != actual.get("args") or \
            expected.get("surface") != actual.get("surface") or \
            expected.get("target") != actual.get("target"):
        diffs.append(Diff("case", "definition-changed",
                          [expected.get("target"), expected.get("args")],
                          [actual.get("target"), actual.get("args")],
                          note="re-record the corpus for this case"))
    diffs += compare(expected.get("result"), actual.get("result"), case_id, rules)
    return diffs


def failing(diffs: list[Diff]) -> list[Diff]:
    return [d for d in diffs if d.status != "intended"]


def numeric_rel(d: Diff) -> float | None:
    if _is_num(d.expected) and _is_num(d.actual):
        a, b = float(d.expected), float(d.actual)
        den = max(abs(a), abs(b))
        return abs(a - b) / den if den else 0.0
    return None
