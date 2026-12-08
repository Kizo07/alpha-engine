"""Dataset-version manifests for the Research Knowledge Plane (Phase 1).

A manifest is the portable, JSON-serializable description of one
``dataset_version`` row (see the KB canonical schema): which dataset, which
spec version, who provided it, which vintage it was snapshotted at, what
time span it covers, a hash of its schema contract, and its lineage.

Inputs mirror the existing conventions:

- ``datasets/*.yaml`` specs via :func:`alpha_engine.datasets.load_dataset_specs`
  (single source of truth for columns, origin and lineage),
- row counts / coverage from ``catalog.db`` via a read-only DuckDB
  connection (the ``catalog._connect_ro`` degrade-gracefully pattern),
- point-in-time membership context from ``data/meta`` PIT intervals
  (see :mod:`alpha_engine.extdata.universe_pit`).

All readers degrade gracefully: a missing or locked catalog yields
``built: False`` with ``None`` coverage/rows instead of raising, so agents
can still record *which* dataset version was intended.
"""
from __future__ import annotations

import glob
import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from .catalog import _connect_ro
from .config import catalog_path, data_dir, meta_dir, resolve_config
from .datasets import load_dataset_specs

MANIFEST_SCHEMA = "alpha_engine.dataset_manifest/1"
"""Schema tag stamped on every manifest produced by this module."""

_DATASET_KEY = "dataset_key"

#: Datasets that carry (or describe) point-in-time universe membership and
#: therefore embed the ``pit`` block in their manifest.
PIT_DATASETS = frozenset({
    "sp500_membership_intervals",
    "sp500_membership_pit",
    "universe",
})

_LAYER_SCHEMA = {"raw": "main", "staging": "staging", "mart": "marts"}


# ---------------------------------------------------------------------------
# canonical JSON + hashing primitives (also reused by knowledge_commit)
# ---------------------------------------------------------------------------

def _to_jsonable(obj: Any) -> Any:
    """Recursively convert ``obj`` to JSON-native types.

    Handles numpy scalars/arrays, pandas Timestamps, datetimes/dates and
    sets; anything else must already be JSON-native (TypeError otherwise).
    """
    import numpy as np
    import pandas as pd

    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj
    if isinstance(obj, np.generic):
        return _to_jsonable(obj.item())
    if isinstance(obj, np.ndarray):
        return [_to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_to_jsonable(v) for v in obj),
                      key=lambda v: json.dumps(v, sort_keys=True, default=str))
    raise TypeError(f"object of type {type(obj).__name__} is not JSON-serializable")


def canonical_json(obj: Any) -> str:
    """Canonical JSON string for hashing: sorted keys, compact separators.

    Deterministic across processes for the same logical payload (dict key
    order and numpy/pandas scalar wrappers do not affect the output).
    """
    return json.dumps(_to_jsonable(obj), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def sha256_hex(text: str) -> str:
    """SHA-256 hex digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def utcnow_iso() -> str:
    """Current UTC time as an ISO-8601 string with ``Z`` suffix."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# spec-level helpers
# ---------------------------------------------------------------------------

def schema_hash(spec: dict) -> str:
    """Hash of the dataset's schema contract.

    Covers the dataset name, spec ``version`` and the ordered
    ``(name, dtype)`` column list, so any contract change (rename, retype,
    reorder, version bump) yields a different hash.
    """
    payload = {
        "dataset": spec["dataset"],
        "version": spec.get("version"),
        "columns": [(c["name"], c["dtype"]) for c in spec.get("columns", [])],
    }
    return sha256_hex(canonical_json(payload))


def provider_for_spec(spec: dict) -> str:
    """Best-effort provider string for a spec.

    Prefers the ingest tool path (``alpha_engine.ingest.…``), then the
    schema.org creator, else ``"unknown"``. Never raises on missing keys.
    """
    ingest = spec.get("ingest") or {}
    if isinstance(ingest, dict) and ingest.get("tool"):
        return str(ingest["tool"])
    sgo = spec.get("schema_org") or {}
    if isinstance(sgo, dict) and sgo.get("creator"):
        return str(sgo["creator"])
    return "unknown"


def _relation_for(spec: dict) -> tuple[str, str]:
    """``(schema, relation)`` for a spec inside the catalog database.

    Mirrors :func:`alpha_engine.datasets._relation_for`: raw specs map to
    their DuckDB view in ``main``; staging/mart specs map to their dbt
    model relation.
    """
    if spec["layer"] == "raw":
        return "main", spec["origin"]["view"]
    model = spec["origin"]["model"]
    schema, _, name = model.rpartition(".")
    if not schema:
        schema = _LAYER_SCHEMA[spec["layer"]]
    return schema, name


def _relation_exists(con: Any, schema: str, name: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM information_schema.tables "
        "WHERE table_schema=? AND table_name=?",
        [schema, name]).fetchone()
    return row is not None


# ---------------------------------------------------------------------------
# catalog-backed introspection (graceful when the store is unavailable)
# ---------------------------------------------------------------------------

def coverage_for_dataset(spec: dict, cfg: dict | None = None) -> dict | None:
    """Coverage block for one spec, or ``None`` when not built/queryable.

    Returns ``{"start", "end", "rows"}`` for relations with a ``date``
    column, ``{"rows"}`` for relations without one. A missing/locked
    catalog or a missing relation yields ``None`` (never raises).
    """
    cfg = resolve_config(cfg)
    con = _connect_ro(cfg)
    if con is None:
        return None
    try:
        schema, rel = _relation_for(spec)
        try:
            if not _relation_exists(con, schema, rel):
                return None
            has_date = any(c.get("name") == "date"
                           for c in spec.get("columns", []))
            if has_date:
                row = con.execute(
                    f'SELECT min(date), max(date), count(*) '
                    f'FROM "{schema}"."{rel}"').fetchone()
                if row is None or row[2] == 0:
                    return {"start": None, "end": None, "rows": 0}
                lo = str(row[0])[:10] if row[0] is not None else None
                hi = str(row[1])[:10] if row[1] is not None else None
                return {"start": lo, "end": hi, "rows": int(row[2])}
            row = con.execute(
                f'SELECT count(*) FROM "{schema}"."{rel}"').fetchone()
            return {"rows": int(row[0]) if row else 0}
        except duckdb.Error:
            return None
    finally:
        con.close()


def vintage_for_spec(spec: dict, cfg: dict | None = None) -> str | None:
    """Vintage (snapshot date ``YYYY-MM-DD``) for one spec, or ``None``.

    Raw specs: newest mtime of the files matching ``origin.location``
    under the data root. Staging/mart specs: mtime of ``catalog.db``
    (dbt is the sole writer). Missing files yield ``None``.
    """
    from .store import catalog_db, read_root
    cfg = resolve_config(cfg)
    root = read_root(cfg)
    origin = spec.get("origin") or {}
    try:
        if origin.get("kind") == "file" and origin.get("location"):
            paths = sorted(glob.glob(str(root / origin["location"])))
            if not paths:
                return None
            newest = max(Path(p).stat().st_mtime for p in paths)
        else:
            cpath = catalog_db(cfg)
            if not cpath.exists():
                return None
            newest = cpath.stat().st_mtime
        return datetime.fromtimestamp(newest, tz=timezone.utc).date().isoformat()
    except OSError:
        return None


def pit_intervals_summary(cfg: dict | None = None) -> dict:
    """Point-in-time universe context from ``data/meta``.

    Reads ``sp500_membership_intervals.parquet``,
    ``sp500_membership_pit.parquet`` and ``universe.parquet`` when present.
    Each section reports ``{"present", "rows", ...}``; absent files yield
    ``{"present": False}``. Never raises on missing/corrupt files.
    """
    import pandas as pd

    from .store import read_root
    cfg = resolve_config(cfg)
    mdir = read_root(cfg) / "meta"

    def _interval_block(path: Path) -> dict:
        if not path.exists():
            return {"present": False}
        try:
            df = pd.read_parquet(path)
        except Exception:
            return {"present": True, "rows": None, "error": "unreadable"}
        block: dict[str, Any] = {"present": True, "rows": int(len(df))}
        if df.empty:
            block.update({"tickers": 0, "start": None, "end": None})
            return block
        try:
            if "ticker" in df.columns:
                block["tickers"] = int(df["ticker"].nunique())
            for col, key in (("start", "start"), ("end", "end")):
                if col in df.columns:
                    vals = pd.to_datetime(df[col], errors="coerce").dropna()
                    block[key] = (str(vals.min().date()) if key == "start"
                                  else str(vals.max().date())) if len(vals) else None
            if "snapshot_date" in df.columns:
                vals = pd.to_datetime(df["snapshot_date"],
                                      errors="coerce").dropna()
                block["start"] = str(vals.min().date()) if len(vals) else None
                block["end"] = str(vals.max().date()) if len(vals) else None
                if "ticker" in df.columns:
                    block["tickers"] = int(df["ticker"].nunique())
        except Exception:
            block["error"] = "unreadable-columns"
        return block

    def _snapshot_block(path: Path) -> dict:
        if not path.exists():
            return {"present": False}
        try:
            df = pd.read_parquet(path)
        except Exception:
            return {"present": True, "rows": None, "error": "unreadable"}
        out: dict[str, Any] = {"present": True, "rows": int(len(df))}
        if "ticker" in df.columns and not df.empty:
            out["tickers"] = int(df["ticker"].nunique())
        return out

    return {
        "intervals": _interval_block(mdir / "sp500_membership_intervals.parquet"),
        "pit_panel": _interval_block(mdir / "sp500_membership_pit.parquet"),
        "snapshot": _snapshot_block(mdir / "universe.parquet"),
    }


# ---------------------------------------------------------------------------
# manifests
# ---------------------------------------------------------------------------

def manifest_for_dataset(name: str, cfg: dict | None = None,
                         specs: dict | None = None) -> dict:
    """Build the dataset-version manifest for dataset ``name``.

    Raises ``ValueError`` when ``name`` matches no spec. Catalog-backed
    fields degrade to ``None``/``False`` when the store is unavailable;
    spec-derived fields (key, version, schema hash, lineage) are always
    populated.
    """
    cfg = resolve_config(cfg)
    specs = specs if specs is not None else load_dataset_specs(cfg)
    if name not in specs:
        known = ", ".join(sorted(specs))
        raise ValueError(f"unknown dataset '{name}'; known datasets: {known}.")
    spec = specs[name]
    coverage = coverage_for_dataset(spec, cfg)
    schema, rel = _relation_for(spec)
    origin = spec.get("origin") or {}
    lineage: dict[str, Any] = {"origin_kind": origin.get("kind")}
    if origin.get("kind") == "file":
        lineage["location"] = origin.get("location")
        lineage["format"] = origin.get("format", "parquet")
        lineage["view"] = origin.get("view")
    else:
        lineage["model"] = origin.get("model")
        lineage["depends_on"] = list(origin.get("depends_on") or [])
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        _DATASET_KEY: name,
        "spec_version": spec.get("version"),
        "layer": spec.get("layer"),
        "description": (spec.get("description") or "").strip(),
        "provider": provider_for_spec(spec),
        "vintage": vintage_for_spec(spec, cfg),
        "coverage": ({"start": coverage.get("start"),
                      "end": coverage.get("end")}
                     if coverage and "start" in coverage else None),
        "rows": coverage.get("rows") if coverage else None,
        "built": coverage is not None,
        "schema_hash": schema_hash(spec),
        "columns": [{"name": c["name"], "dtype": c["dtype"]}
                    for c in spec.get("columns", [])],
        "relation": {"schema": schema, "name": rel},
        "lineage": lineage,
        "generated_at": utcnow_iso(),
    }
    if name in PIT_DATASETS:
        manifest["pit"] = pit_intervals_summary(cfg)
    return manifest


def generate_manifests(cfg: dict | None = None, specs: dict | None = None,
                       keys: list[str] | None = None) -> list[dict]:
    """Build manifests for all specs (or the ``keys`` subset).

    Manifests are sorted by ``dataset_key``. Raises ``ValueError`` when any
    requested key matches no spec.
    """
    cfg = resolve_config(cfg)
    specs = specs if specs is not None else load_dataset_specs(cfg)
    if keys is not None:
        unknown = [k for k in keys if k not in specs]
        if unknown:
            raise ValueError(f"unknown dataset(s): {', '.join(unknown)}.")
        names = sorted(keys)
    else:
        names = sorted(specs)
    return [manifest_for_dataset(n, cfg, specs) for n in names]


def manifest_ref(manifest: dict) -> str:
    """Short immutable reference for an experiment bundle's dataset list.

    Format: ``dataset_key@schema_hash[:12]:vintage`` (``vintage`` renders
    as ``unbuilt`` when the manifest has none).
    """
    key = manifest.get(_DATASET_KEY, "?")
    digest = str(manifest.get("schema_hash") or "?")[:12]
    vintage = manifest.get("vintage") or "unbuilt"
    return f"{key}@{digest}:{vintage}"


def manifest_digest(manifest: dict) -> str:
    """SHA-256 over the canonical manifest bytes (excludes ``generated_at``)."""
    payload = {k: v for k, v in manifest.items() if k != "generated_at"}
    return sha256_hex(canonical_json(payload))


def validate_manifest(manifest: dict) -> list[str]:
    """Return a list of problems with ``manifest`` ([] = valid)."""
    problems: list[str] = []
    if not isinstance(manifest, dict):
        return ["manifest must be a dict"]
    for field in ("schema", _DATASET_KEY, "spec_version", "layer",
                  "provider", "schema_hash", "columns", "lineage"):
        if field not in manifest:
            problems.append(f"missing required field '{field}'")
    digest = manifest.get("schema_hash")
    if (digest is not None
            and (not isinstance(digest, str) or len(digest) != 64)):
        problems.append("schema_hash must be a 64-char hex string")
    cov = manifest.get("coverage")
    if cov is not None and not isinstance(cov, dict):
        problems.append("coverage must be a dict or null")
    if _DATASET_KEY in manifest and manifest[_DATASET_KEY] in PIT_DATASETS \
            and "pit" not in manifest:
        problems.append(f"{manifest[_DATASET_KEY]} manifest should embed 'pit'")
    return problems


def write_manifests(path: str | Path, cfg: dict | None = None,
                    specs: dict | None = None,
                    keys: list[str] | None = None) -> Path:
    """Write manifests as JSON to ``path`` (parents created). Returns ``path``."""
    manifests = generate_manifests(cfg, specs, keys)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {"schema": MANIFEST_SCHEMA, "generated_at": utcnow_iso(),
           "manifests": manifests}
    out.write_text(json.dumps(doc, indent=2) + "\n")
    return out
