"""Immutable, versioned data snapshots (v2 data plane, P1a).

Layout under the data root (``config.data_dir``)::

    snapshots/<UTCts>-<hash8>/
        parquet/<prices|benchmarks|factors|ext|fundamentals|lse|meta>/...
                         reflink copies of the source parquet (read-only)
        catalog.duckdb   raw views -> THIS snapshot's parquet (paths
                         relative to the snapshot dir, resolved at connect
                         time: relocatable) + dbt staging views / marts
        panels/          dense date x ticker panels, np.load(mmap_mode="r")
            dates.npy            datetime64 index (weekday-filtered store dates)
            tickers.json         sorted ticker columns
            present.npy          bool: a (date, ticker) row exists
            <field>.npy          float64, forward-filled over the full history
            valid_<field>.npy    bool: the raw value is non-null
        manifest.json    id, created_at, code/config/input hashes, per-dataset
                         coverage + schema_hash, panel shape, build info
        leases/          pin files {pid, expires_at, note}
    current -> snapshots/<id>          relative symlink, swapped atomically
    catalog.db -> current/catalog.duckdb   legacy path for external tools

The source tree (``prices/``, ``lse/``, ...) stays the writable landing
area for ingest; nothing reads it directly once a snapshot exists. Readers
resolve every path through this module:

* ``active_snapshot()`` -- the snapshot pinned for this call (contextvar)
  or ``current``; ``None`` before the first snapshot (legacy layout).
* ``pinned(id=None)`` -- pin a snapshot for the duration of a call, so all
  reads inside see one consistent version even if ``current`` flips.
* ``read_root()`` / ``read_path()`` / ``catalog_db()`` -- path resolution
  with the legacy fallback.
* ``wide_matrix()`` / ``price_panels()`` -- mmap-backed panel reads that
  reproduce the old DuckDB->polars pivots exactly.
* ``lease()`` / ``gc()`` / ``list_snapshots()`` -- pinning and retention.
* ``build_snapshot()`` -- the builder (``alpha-engine build``).

Panels are read-only memory maps shared by every process through the page
cache. Frames handed out are views on a cached base frame; pandas
copy-on-write (pandas >= 3) copies on the first mutation, so callers can
never write into a snapshot.
"""
from __future__ import annotations

import contextlib
import contextvars
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .config import ROOT, catalog_path, data_dir, resolve_config

SNAPSHOTS = "snapshots"
CURRENT = "current"
MANIFEST = "manifest.json"
BUILDING = ".building"
CATALOG = "catalog.duckdb"
LEGACY_BACKUP = "catalog.db.pre-snapshot"
FORMAT_VERSION = 1

#: source subtrees copied (reflinked) into every snapshot
SOURCE_DIRS = ("prices", "benchmarks", "factors", "ext", "fundamentals",
               "lse", "meta")
#: never copied: backups, temp files, ingest caches
_EXCLUDE_DIRS = {"pit_cache"}
_EXCLUDE_SUFFIX_MARKERS = (".bak-", ".tmp", ".partial")

PANEL_FIELDS = ("adj_close", "close", "open", "high", "low", "volume")
_WEEKDAY = "extract(dow from cast(date as date)) not in (0, 6)"

FAULT_ENV = "ALPHA_ENGINE_SNAPSHOT_FAULT"   # test hook: fail at a stage


class SnapshotError(RuntimeError):
    """Build / resolution failure (current is never touched)."""


# ------------------------------------------------------------------ model
@dataclass(frozen=True)
class Snapshot:
    id: str
    path: Path

    @property
    def parquet(self) -> Path:
        return self.path / "parquet"

    @property
    def catalog(self) -> Path:
        return self.path / CATALOG

    @property
    def panels_dir(self) -> Path:
        return self.path / "panels"

    @property
    def leases_dir(self) -> Path:
        return self.path / "leases"

    def manifest(self) -> dict:
        try:
            return json.loads((self.path / MANIFEST).read_text())
        except (OSError, ValueError):
            return {}


def storage_cfg(cfg: dict | None = None) -> dict:
    cfg = resolve_config(cfg)
    snap = ((cfg.get("storage") or {}).get("snapshots") or {})
    return {
        "keep_last": int(snap.get("keep_last", 7)),
        "keep_month_ends": int(snap.get("keep_month_ends", 6)),
        "max_gb": float(snap.get("max_gb", 15)),
        "gc_on_build": bool(snap.get("gc_on_build", True)),
        "build_lock_wait_s": float(snap.get("build_lock_wait_s", 900)),
        # page-cache warm-up of a new snapshot before `current` flips
        "prewarm": bool(snap.get("prewarm", True)),
        "prewarm_rate_mb_s": float(snap.get("prewarm_rate_mb_s", 400)),
    }


def snapshots_dir(cfg: dict | None = None) -> Path:
    return data_dir(cfg) / SNAPSHOTS


def _is_complete(p: Path) -> bool:
    return (p / MANIFEST).is_file() and not (p / BUILDING).exists()


def current_snapshot(cfg: dict | None = None) -> Snapshot | None:
    """The snapshot ``current`` points at, or None (legacy layout)."""
    link = data_dir(cfg) / CURRENT
    try:
        target = os.readlink(link)
    except OSError:
        return None
    path = (link.parent / target)
    if not _is_complete(path):
        return None
    return Snapshot(Path(target).name, path)


def get_snapshot(snapshot_id: str | None = None,
                 cfg: dict | None = None) -> Snapshot:
    """Resolve an id (None -> active/current). Raises SnapshotError."""
    if snapshot_id in (None, "", CURRENT):
        snap = active_snapshot(cfg)
        if snap is None:
            raise SnapshotError("no snapshot built yet "
                                "(run `alpha-engine build --skip-ingest`)")
        return snap
    path = snapshots_dir(cfg) / str(snapshot_id)
    if "/" in str(snapshot_id) or not _is_complete(path):
        raise SnapshotError(f"unknown or incomplete snapshot {snapshot_id!r}")
    return Snapshot(str(snapshot_id), path)


# ------------------------------------------------------------- pinning
_PIN: contextvars.ContextVar[tuple[str, Snapshot] | None] = \
    contextvars.ContextVar("alpha_engine_snapshot_pin", default=None)


def _root_key(cfg: dict | None) -> str:
    return str(data_dir(cfg))


def active_snapshot(cfg: dict | None = None) -> Snapshot | None:
    """Pinned snapshot for this context (same data root), else current."""
    pin = _PIN.get()
    if pin is not None and pin[0] == _root_key(cfg):
        return pin[1]
    return current_snapshot(cfg)


@contextlib.contextmanager
def pinned(snapshot_id: str | None = None,
           cfg: dict | None = None) -> Iterator[Snapshot | None]:
    """Pin one snapshot for every read inside the block.

    ``snapshot_id=None`` keeps an enclosing pin, else pins ``current``
    (yields None in the legacy layout). In-process only; use ``lease()``
    to protect a snapshot from GC across processes / long jobs.
    """
    root = _root_key(cfg)
    outer = _PIN.get()
    if snapshot_id is None and outer is not None and outer[0] == root:
        yield outer[1]
        return
    snap = (get_snapshot(snapshot_id, cfg) if snapshot_id is not None
            else current_snapshot(cfg))
    token = _PIN.set((root, snap) if snap is not None else None)
    try:
        yield snap
    finally:
        _PIN.reset(token)


def active_snapshot_id(cfg: dict | None = None) -> str | None:
    try:
        snap = active_snapshot(cfg)
    except Exception:  # noqa: BLE001 - stamping must never fail a call
        return None
    return snap.id if snap is not None else None


# ------------------------------------------------------------------ as-of
_DATA_END: dict[str, Any] = {}
_ASOF: contextvars.ContextVar[Any] = \
    contextvars.ContextVar("alpha_engine_as_of", default=None)


def snapshot_data_end(snap: Snapshot | None):
    """Last data date of `snap` (``datetime.date``): the manifest's panel
    end, else the panel index; None in the legacy layout."""
    from datetime import date
    if snap is None:
        return None
    key = str(snap.path)
    hit = _DATA_END.get(key)
    if hit is not None:
        return hit
    end = None
    last = ((snap.manifest().get("panels") or {}).get("last_date"))
    if last:
        end = date.fromisoformat(str(last)[:10])
    else:
        ps = panel_set(snap)
        if ps is not None and len(ps.dates):
            end = date.fromisoformat(str(ps.dates[-1])[:10])
    if end is not None:
        _DATA_END[key] = end
    return end


def resolve_as_of(start=None, end=None, cfg: dict | None = None,
                  snapshot: Snapshot | None = None):
    """The ``AsOf`` of the pinned/current (or given) snapshot, narrowed
    to [start, end]. "Today" is the snapshot's data end, never the wall
    clock; only the legacy pre-snapshot layout (no manifest) falls back
    to the calendar date."""
    from datetime import date
    from .core.ontology import AsOf
    snap = snapshot if snapshot is not None else active_snapshot(cfg)
    data_end = snapshot_data_end(snap) or date.today()
    base = AsOf(snapshot_id=snap.id if snap is not None else None,
                data_end=data_end, end=data_end)
    return base.window(_day(start), _day(end)) if (start or end) else base


@contextlib.contextmanager
def reading(as_of) -> Iterator[Any]:
    """Bind `as_of` for every read inside the block (op adapter): the
    panel / catalog readers clip their windows to ``as_of.end``."""
    token = _ASOF.set(as_of)
    try:
        yield as_of
    finally:
        _ASOF.reset(token)


def current_as_of():
    """The AsOf bound by ``reading()`` (None outside an op call)."""
    return _ASOF.get()


def as_of_today(cfg: dict | None = None):
    """'Today' for default windows (``datetime.date``): the bound AsOf's
    data end, else the active snapshot's (wall clock only in the legacy
    layout). Freshness/staleness checks use the real clock instead."""
    a = current_as_of()
    if a is not None:
        return a.data_end
    return resolve_as_of(cfg=cfg).data_end


def effective_end(end=None):
    """`end` clipped to the bound AsOf's end (ISO string or None): the
    one look-ahead guard every reader applies (SQL fallbacks included)."""
    a = current_as_of()
    if a is None:
        return end
    if end is None:
        return a.end.isoformat()
    try:
        return min(_as_day(end, "datetime64[D]"),
                   np.datetime64(a.end, "D")).astype(str)
    except (ValueError, TypeError):
        return end


def _guard(frame, as_of):
    """Assert the no-look-ahead contract on a reader's output."""
    if frame is not None and as_of is not None and len(frame.index):
        last = frame.index[-1]
        if np.datetime64(last, "D") > np.datetime64(as_of.end, "D"):
            raise SnapshotError(f"reader returned {last} past as_of.end "
                                f"{as_of.end} (look-ahead)")
    return frame


# --------------------------------------------------------- path resolution
def read_root(cfg: dict | None = None) -> Path:
    """Directory readers resolve dataset files against."""
    snap = active_snapshot(cfg)
    return snap.parquet if snap is not None else data_dir(cfg)


def read_path(cfg: dict | None, *parts: str) -> Path:
    return read_root(cfg).joinpath(*parts)


def catalog_db(cfg: dict | None = None) -> Path:
    """DuckDB file readers open (read-only)."""
    snap = active_snapshot(cfg)
    return snap.catalog if snap is not None else catalog_path(cfg)


def connect_catalog(path: Path | str, read_only: bool = True,
                    config: dict | None = None):
    """Open a catalog DuckDB file with ``file_search_path`` = its own
    directory (symlinks resolved), so the raw views' snapshot-relative
    parquet paths (``parquet/prices/*.parquet``) resolve wherever the
    snapshot lives: a copied / reflinked / moved snapshot works unchanged.
    Every catalog connection the engine opens goes through here."""
    import duckdb
    path = Path(path)
    con = duckdb.connect(str(path), read_only=read_only,
                         config=dict(config or {}))
    try:
        con.execute("SET file_search_path = ?",
                    [str(path.resolve().parent)])
    except Exception:
        con.close()
        raise
    return con


# ------------------------------------------------------------------ panels
class PanelSet:
    """Memory-mapped panels of one snapshot (process-wide cache)."""

    def __init__(self, pdir: Path):
        self.dir = pdir
        self.dates = np.load(pdir / "dates.npy")
        self.tickers: list[str] = json.loads((pdir / "tickers.json").read_text())
        self.pos = {t: i for i, t in enumerate(self.tickers)}
        self.present = np.load(pdir / "present.npy", mmap_mode="r")
        self._lock = threading.Lock()
        self._ff: dict[str, Any] = {}
        self._valid: dict[str, np.ndarray] = {}
        self._index = None
        self._columns = None

    @property
    def index(self):
        import pandas as pd
        if self._index is None:
            self._index = pd.DatetimeIndex(self.dates, name="date")
        return self._index

    @property
    def columns(self):
        import pandas as pd
        if self._columns is None:
            self._columns = pd.Index(self.tickers)
        return self._columns

    def ff_array(self, field: str) -> np.ndarray:
        return self.ff_frame(field).to_numpy()

    def ff_frame(self, field: str):
        """Cached base frame (view on the mmap); never handed out itself."""
        import pandas as pd
        with self._lock:
            fr = self._ff.get(field)
            if fr is None:
                arr = np.load(self.dir / f"{field}.npy", mmap_mode="r")
                fr = pd.DataFrame(arr, index=self.index, columns=self.columns,
                                  copy=False)
                self._ff[field] = fr
            return fr

    def valid(self, field: str) -> np.ndarray:
        with self._lock:
            v = self._valid.get(field)
            if v is None:
                v = np.load(self.dir / f"valid_{field}.npy", mmap_mode="r")
                self._valid[field] = v
            return v

    def rows(self, start, end) -> tuple[int, int]:
        lo = 0 if start is None else int(np.searchsorted(
            self.dates, _as_day(start, self.dates.dtype), "left"))
        hi = len(self.dates) if end is None else int(np.searchsorted(
            self.dates, _as_day(end, self.dates.dtype), "right"))
        return lo, max(lo, hi)


def _as_day(x, dtype) -> np.datetime64:
    """`CAST(? AS DATE)` semantics: the calendar day of a date string."""
    import pandas as pd
    ts = pd.Timestamp(x)
    if ts.tzinfo is not None:
        raise ValueError("tz-aware bound")
    return np.datetime64(ts.normalize().to_datetime64()).astype(dtype)


_PANELS: "OrderedDict[str, PanelSet]" = OrderedDict()
_PANELS_LOCK = threading.Lock()
_PANELS_MAX = 3


def panel_set(snap: Snapshot | None) -> PanelSet | None:
    """Mapped panels of `snap` (None when absent / legacy layout)."""
    if snap is None:
        return None
    key = str(snap.path)
    with _PANELS_LOCK:
        ps = _PANELS.get(key)
        if ps is not None:
            _PANELS.move_to_end(key)
            return ps
    pdir = snap.panels_dir
    if not (pdir / "dates.npy").is_file():
        return None
    ps = PanelSet(pdir)
    with _PANELS_LOCK:
        _PANELS[key] = ps
        while len(_PANELS) > _PANELS_MAX:
            _PANELS.popitem(last=False)
    return ps


def panel(field: str, snapshot: Snapshot | str | None = None,
          cfg: dict | None = None):
    """Full-history forward-filled panel of `field` (read-only DataFrame
    view on the mmap; dates x sorted tickers)."""
    snap = snapshot if isinstance(snapshot, Snapshot) else \
        get_snapshot(snapshot, cfg)
    ps = panel_set(snap)
    if ps is None:
        raise SnapshotError(f"snapshot {snap.id} has no panels")
    return ps.ff_frame(field.lower()).iloc[:, :]


def wide_matrix(field: str, tickers, start=None, end=None,
                cfg: dict | None = None):
    """Window form of ``read_wide`` (AsOf from the active snapshot and
    the bound AsOf, narrowed to [start, end])."""
    return read_wide(_window_as_of(start, end, cfg), field, tickers, cfg)


def _day(x):
    """`CAST(? AS DATE)` of a bound as ``datetime.date`` (None passes)."""
    if x is None:
        return None
    return _as_day(x, "datetime64[D]").astype(object)


def _window_as_of(start, end, cfg):
    start, end = _day(start), _day(end)
    bound = current_as_of()
    if bound is not None:
        return bound.window(start, end) if (start or end) else bound
    return resolve_as_of(start, end, cfg)


def read_wide(as_of, field: str, tickers, cfg: dict | None = None):
    """The snapshot reader for wide matrices: rows in [as_of.start,
    as_of.end] only (never past ``as_of.end``).

    Exact panel equivalent of the old ``_wide_from_db(ffill=False,
    drop_allna=True)`` pivot: raw values (NaN where no row / null),
    columns = requested tickers with a row in the window (sorted), rows
    with at least one non-NaN value. Returns None for "no rows" and
    raises LookupError when no panel store is available (caller falls
    back to SQL)."""
    import pandas as pd
    ps = panel_set(active_snapshot(cfg))
    if ps is None:
        raise LookupError("no panel store")
    start, end = as_of.start, as_of.end
    lo, hi = ps.rows(start, end)
    want = sorted({t for t in tickers if t in ps.pos})
    if not want or hi <= lo:
        return None
    cidx = np.fromiter((ps.pos[t] for t in want), dtype=np.intp,
                       count=len(want))
    pres = ps.present[lo:hi][:, cidx]
    has = pres.any(axis=0)
    if not has.any():
        return None
    cidx = cidx[has]
    ff = ps.ff_array(field)[lo:hi][:, cidx]
    val = ps.valid(field)[lo:hi][:, cidx]
    raw = np.where(val, ff, np.nan)
    keep = ~np.isnan(raw).all(axis=1)
    out = pd.DataFrame(raw[keep], index=ps.index[lo:hi][keep],
                       columns=pd.Index([want[i] for i in np.flatnonzero(has)]),
                       copy=False)
    return _guard(out, as_of)


def price_panels(fields, start=None, end=None, cfg: dict | None = None):
    """Window form of ``read_panels`` (see ``wide_matrix``)."""
    return read_panels(_window_as_of(start, end, cfg), fields, cfg)


def read_panels(as_of, fields, cfg: dict | None = None):
    """The snapshot reader for factor panels: rows in [as_of.start,
    as_of.end] only (never past ``as_of.end``).

    Exact panel equivalent of the old full-store polars pivots used by
    ``factor_lab.load_price_panels`` (weekday rows in [start, end], every
    ticker with a row in the window, forward-filled within the window).

    Returns {FIELD: DataFrame} (zero-copy views when no window correction
    is needed), None when the window has no rows; raises LookupError when
    no panel store is available."""
    import pandas as pd
    ps = panel_set(active_snapshot(cfg))
    if ps is None:
        raise LookupError("no panel store")
    lo, hi = ps.rows(as_of.start, as_of.end)
    if hi <= lo:
        return None
    has = ps.present[lo:hi].any(axis=0)
    all_cols = bool(has.all())
    cidx = np.flatnonzero(has)
    cols = ps.columns if all_cols else ps.columns[cidx]
    out = {}
    for field in fields:
        base = ps.ff_frame(field)
        ff = base.to_numpy()
        # Cells forward-filled from before `start` must read NaN (the old
        # pivot only saw rows inside the window): columns whose first
        # window row is not a valid value yet carry an older value.
        first_valid = ps.valid(field)[lo]
        carried = (~first_valid) & ~np.isnan(ff[lo])
        if not all_cols:
            carried = carried[cidx]
        if not carried.any():
            out[field.upper()] = (base.iloc[lo:hi] if all_cols
                                  else base.iloc[lo:hi, cidx])
            continue
        arr = np.array(ff[lo:hi] if all_cols else ff[lo:hi][:, cidx])
        val = ps.valid(field)[lo:hi]
        if not all_cols:
            val = val[:, cidx]
        for j in np.flatnonzero(carried):
            hits = np.flatnonzero(val[:, j])
            stop = int(hits[0]) if hits.size else arr.shape[0]
            arr[:stop, j] = np.nan
        out[field.upper()] = pd.DataFrame(arr, index=ps.index[lo:hi],
                                          columns=cols, copy=False)
    for fr in out.values():
        _guard(fr, as_of)
    return out


# ------------------------------------------------------------------ leases
def _now() -> float:
    return time.time()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _lease_valid(rec: dict, now: float | None = None) -> bool:
    now = _now() if now is None else now
    if float(rec.get("expires_at", 0)) <= now:
        return False
    pid = rec.get("pid")
    return pid is None or _pid_alive(int(pid))


def lease(snapshot_id: str | None = None, ttl_s: float = 3600.0,
          cfg: dict | None = None, pid: int | None = -1,
          note: str = "") -> Path:
    """Pin a snapshot against GC: writes ``leases/<name>.json``.

    ``pid=-1`` (default) ties the lease to this process (GC ignores it once
    the process is gone); ``pid=None`` keeps it until ``expires_at`` (CLI
    pins). Returns the lease path (pass to ``release``)."""
    snap = get_snapshot(snapshot_id, cfg)
    owner = os.getpid() if pid == -1 else pid
    snap.leases_dir.mkdir(exist_ok=True)
    rec = {"snapshot_id": snap.id, "pid": owner,
           "created_at": _now(), "expires_at": _now() + float(ttl_s),
           "note": note}
    name = f"{owner if owner is not None else 'cli'}-{os.urandom(4).hex()}.json"
    path = snap.leases_dir / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, path)
    return path


def release(lease_path: Path | str) -> None:
    Path(lease_path).unlink(missing_ok=True)


@contextlib.contextmanager
def leased(snapshot_id: str | None = None, ttl_s: float = 3600.0,
           cfg: dict | None = None, note: str = "") -> Iterator[Snapshot]:
    """Pin in-process AND lease against GC for a long-running job."""
    with pinned(snapshot_id, cfg) as snap:
        if snap is None:
            raise SnapshotError("no snapshot to lease")
        lp = lease(snap.id, ttl_s, cfg, note=note)
        try:
            yield snap
        finally:
            release(lp)


def leases(snap: Snapshot, valid_only: bool = True) -> list[dict]:
    out = []
    now = _now()
    for p in sorted(snap.leases_dir.glob("*.json")) if snap.leases_dir.is_dir() else []:
        try:
            rec = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        rec["path"] = str(p)
        rec["valid"] = _lease_valid(rec, now)
        if rec["valid"] or not valid_only:
            out.append(rec)
    return out


# --------------------------------------------------------------- listing
def _du(path: Path, skip: set[str] | None = None) -> int:
    total = 0
    for dirpath, dirnames, filenames in os.walk(path):
        if skip and Path(dirpath) == path:
            dirnames[:] = [d for d in dirnames if d not in skip]
        for f in filenames:
            fp = os.path.join(dirpath, f)
            try:
                st = os.lstat(fp)
            except OSError:
                continue
            if not os.path.islink(fp):
                total += st.st_size
    return total


def derived_bytes(snap_path: Path) -> int:
    """Bytes a snapshot adds on disk: catalog + panels + manifest (its
    parquet/ tree is reflinked, i.e. shares extents with the source)."""
    return _du(snap_path, skip={"parquet"})


def list_snapshots(cfg: dict | None = None,
                   include_incomplete: bool = False) -> list[dict]:
    sdir = snapshots_dir(cfg)
    cur = current_snapshot(cfg)
    out = []
    if not sdir.is_dir():
        return out
    for p in sorted(sdir.iterdir()):
        if not p.is_dir() or p.name.startswith("."):
            continue
        complete = _is_complete(p)
        if not complete and not include_incomplete:
            continue
        snap = Snapshot(p.name, p)
        man = snap.manifest() if complete else {}
        out.append({
            "id": p.name,
            "created_at": man.get("created_at"),
            "complete": complete,
            "current": cur is not None and cur.id == p.name,
            "derived_mb": round(derived_bytes(p) / 2**20, 1),
            "leases": len(leases(snap)) if complete else 0,
            "path": str(p),
        })
    return out


# ----------------------------------------------------------------------- GC
def _month_key(snap_id: str) -> str:
    return snap_id[:6]          # YYYYMM of the UTC id timestamp


def gc_plan(cfg: dict | None = None, keep_last: int | None = None,
            keep_month_ends: int | None = None,
            max_gb: float | None = None) -> dict:
    """Which snapshots GC keeps/removes and why (no side effects)."""
    sc = storage_cfg(cfg)
    keep_last = sc["keep_last"] if keep_last is None else keep_last
    keep_month_ends = (sc["keep_month_ends"] if keep_month_ends is None
                       else keep_month_ends)
    max_gb = sc["max_gb"] if max_gb is None else max_gb
    snaps = list_snapshots(cfg)                 # sorted oldest -> newest
    ids = [s["id"] for s in snaps]
    reasons: dict[str, list[str]] = {i: [] for i in ids}
    protected: set[str] = set()
    for s in snaps:
        if s["current"]:
            reasons[s["id"]].append("current")
            protected.add(s["id"])
        if s["leases"]:
            reasons[s["id"]].append("leased")
            protected.add(s["id"])
    for i in ids[-keep_last:] if keep_last > 0 else []:
        reasons[i].append("recent")
    by_month: dict[str, str] = {}
    for i in ids:
        by_month[_month_key(i)] = i              # last snapshot per month
    for m in sorted(by_month)[-keep_month_ends:] if keep_month_ends > 0 else []:
        reasons[by_month[m]].append("month-end")
    keep = [i for i in ids if reasons[i]]
    # size cap: evict the oldest unprotected keepers until under max_gb
    sizes = {s["id"]: s["derived_mb"] / 1024 for s in snaps}
    total = sum(sizes[i] for i in keep)
    for i in list(keep):
        if total <= max_gb:
            break
        if i in protected:
            continue
        keep.remove(i)
        total -= sizes[i]
        reasons[i].append("evicted:size-cap")
    remove = [i for i in ids if i not in keep]
    return {"keep": keep, "remove": remove, "reasons": reasons,
            "kept_gb": round(total, 3), "max_gb": max_gb}


def _rmtree(path: Path) -> None:
    trash = path.parent / f".trash-{path.name}-{os.getpid()}"
    try:
        os.rename(path, trash)
    except OSError:
        trash = path
    shutil.rmtree(trash, ignore_errors=True)


def gc(cfg: dict | None = None, dry_run: bool = False, **kw) -> dict:
    """Apply the GC plan. Never removes ``current`` or leased snapshots;
    also clears stale incomplete builds when no build holds the lock."""
    plan = gc_plan(cfg, **kw)
    if dry_run:
        return {**plan, "dry_run": True}
    sdir = snapshots_dir(cfg)
    removed = []
    cur = current_snapshot(cfg)
    for i in plan["remove"]:
        snap = Snapshot(i, sdir / i)
        # re-check right before removal (pins can appear concurrently)
        if (cur is not None and cur.id == i) or leases(snap):
            continue
        _rmtree(snap.path)
        removed.append(i)
    stale = []
    if sdir.is_dir():
        with _build_lock(cfg, wait_s=0, missing_ok=True) as got:
            if got:
                for p in sdir.iterdir():
                    if not p.is_dir():
                        continue
                    if p.name.startswith(".trash-"):
                        shutil.rmtree(p, ignore_errors=True)
                        stale.append(p.name)
                    elif (p / BUILDING).exists():
                        _rmtree(p)
                        stale.append(p.name)
    return {**plan, "removed": removed, "stale_removed": stale,
            "dry_run": False}


# --------------------------------------------------------------- hashing
_CODE_GLOBS = ("src/alpha_engine/**/*.py", "dbt_alpha/models/**/*.sql",
               "dbt_alpha/dbt_project.yml", "datasets/**/*.yaml",
               "datasets/_schema.json")


def code_hash() -> str:
    """sha256 over the engine's code/spec files (captures uncommitted
    edits; the git HEAD is recorded separately for humans)."""
    h = hashlib.sha256()
    files: set[Path] = set()
    for g in _CODE_GLOBS:
        files.update(p for p in ROOT.glob(g) if p.is_file()
                     and "__pycache__" not in p.parts)
    for p in sorted(files):
        h.update(str(p.relative_to(ROOT)).encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def config_hash(cfg: dict | None = None) -> str:
    cfg = resolve_config(cfg)
    text = json.dumps(cfg, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _git_info() -> dict:
    def _git(*args: str) -> str | None:
        try:
            r = subprocess.run(["git", "-C", str(ROOT), *args],
                               capture_output=True, text=True, timeout=10)
            return r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None
    head = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"git_head": head, "dirty": bool(status) if status is not None
            else None}


def _source_files(root: Path) -> list[Path]:
    out = []
    for name in SOURCE_DIRS:
        base = root / name
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames
                                 if d not in _EXCLUDE_DIRS
                                 and not d.startswith("."))
            for f in sorted(filenames):
                if f.startswith(".") or any(m in f for m in
                                            _EXCLUDE_SUFFIX_MARKERS):
                    continue
                out.append(Path(dirpath) / f)
    return out


def inputs_hash(root: Path) -> str:
    """Fingerprint of the source tree (relpath, size, mtime_ns)."""
    h = hashlib.sha256()
    for p in _source_files(root):
        if p.name == "catalog.jsonld":          # derived by the build itself
            continue
        st = p.stat()
        h.update(f"{p.relative_to(root)}\0{st.st_size}\0{st.st_mtime_ns}\n"
                 .encode())
    return h.hexdigest()


# --------------------------------------------------------------- builder
@contextlib.contextmanager
def _build_lock(cfg: dict | None, wait_s: float,
                missing_ok: bool = False) -> Iterator[bool]:
    sdir = snapshots_dir(cfg)
    if missing_ok and not sdir.is_dir():
        yield True
        return
    sdir.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(sdir / ".build.lock"), os.O_RDWR | os.O_CREAT, 0o644)
    got = False
    try:
        deadline = time.monotonic() + max(0.0, wait_s)
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                got = True
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.5)
        yield got
    finally:
        if got:
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _copy_sources(src_root: Path, dst: Path) -> int:
    """Reflink (btrfs/xfs; full copy elsewhere -- never hardlinks, which
    would share inodes with the writable source) every source file."""
    files = _source_files(src_root)
    n = 0
    by_dir: dict[Path, list[Path]] = {}
    for f in files:
        by_dir.setdefault(f.parent, []).append(f)
    for d, fs in by_dir.items():
        out = dst / d.relative_to(src_root)
        out.mkdir(parents=True, exist_ok=True)
        for i in range(0, len(fs), 500):
            chunk = [str(f) for f in fs[i:i + 500]]
            subprocess.run(["cp", "--reflink=auto", "--preserve=mode,timestamps",
                            *chunk, str(out)], check=True)
        n += len(fs)
    return n


def _fault(stage: str) -> None:
    if os.environ.get(FAULT_ENV, "").strip() == stage:
        raise SnapshotError(f"injected fault at stage {stage!r} "
                            f"({FAULT_ENV})")


# ------------------------------------------------------- page-cache warm
#: parquet subtrees MCP reads hit directly (catalog views + LSE reads)
HOT_PARQUET = ("prices", "lse", "benchmarks", "factors", "meta")


def hot_files(snap: Snapshot, parts=("panels", "catalog", "parquet")
              ) -> list[Path]:
    """A snapshot's read-hot files in warm-up priority order: panels
    (adj_close first: every momentum/factor call reads it), the catalog,
    then the parquet the raw views and LSE reads scan."""
    out: list[Path] = []
    if "panels" in parts:
        pdir = snap.panels_dir
        names = ["dates.npy", "tickers.json", "present.npy"]
        for f in PANEL_FIELDS:
            names += [f"{f}.npy", f"valid_{f}.npy"]
        out += [pdir / n for n in names]
    if "catalog" in parts:
        out.append(snap.catalog)
    if "parquet" in parts:
        for sub in HOT_PARQUET:
            d = snap.parquet / sub
            if d.is_dir():
                out += sorted(p for p in d.rglob("*.parquet") if p.is_file())
    return [p for p in out if p.is_file()]


def _fadvise(fd: int, advice: int) -> None:
    with contextlib.suppress(AttributeError, OSError):
        os.posix_fadvise(fd, 0, 0, advice)


def prewarm(snap: Snapshot, parts=("panels", "catalog", "parquet"),
            rate_mb_s: float | None = None, pause=None,
            chunk_mb: float = 8.0) -> dict:
    """Read a snapshot's hot files into the page cache, sequentially.

    One reader, ``POSIX_FADV_WILLNEED`` + chunked reads, optionally paced
    to `rate_mb_s` and held while ``pause()`` is true (memory pressure).
    Moves the cold-read burst that followed a `current` flip (30 agents
    faulting the new inodes at once, P1 load test) to one paced pass the
    builder / daemon runs. Never raises."""
    t0 = time.perf_counter()
    nbytes = nfiles = 0
    paused_s = 0.0
    chunk = max(1, int(chunk_mb * 2**20))
    for p in hot_files(snap, parts):
        try:
            fd = os.open(p, os.O_RDONLY)
        except OSError:
            continue
        try:
            _fadvise(fd, getattr(os, "POSIX_FADV_WILLNEED", 3))
            while True:
                if pause is not None:
                    t_p = time.perf_counter()
                    for _ in range(120):          # hold at most ~60 s/chunk
                        if not pause():
                            break
                        time.sleep(0.5)
                    paused_s += time.perf_counter() - t_p
                buf = os.read(fd, chunk)
                if not buf:
                    break
                nbytes += len(buf)
                if rate_mb_s:
                    ahead = nbytes / (rate_mb_s * 2**20) - (
                        time.perf_counter() - t0 - paused_s)
                    if ahead > 0:
                        time.sleep(ahead)
            nfiles += 1
        except OSError:
            pass
        finally:
            os.close(fd)
    return {"files": nfiles, "mb": round(nbytes / 2**20, 1),
            "seconds": round(time.perf_counter() - t0, 2),
            "paused_s": round(paused_s, 2)}


def drop_page_cache(snap: Snapshot, parts=("panels", "catalog", "parquet")
                    ) -> dict:
    """``POSIX_FADV_DONTNEED`` a (superseded) snapshot's hot files: its
    clean page-cache pages are released now instead of under reclaim
    pressure (a flip otherwise doubles the cached working set until the
    kernel evicts the old inodes). Pages still mapped by a reader stay;
    later readers simply re-read. Never raises."""
    nfiles = 0
    for p in hot_files(snap, parts):
        try:
            fd = os.open(p, os.O_RDONLY)
        except OSError:
            continue
        try:
            _fadvise(fd, getattr(os, "POSIX_FADV_DONTNEED", 4))
            nfiles += 1
        finally:
            os.close(fd)
    return {"files": nfiles}


def _new_id(cfg: dict | None, ihash: str, chash: str, fhash: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short = hashlib.sha256(f"{ihash}{chash}{fhash}".encode()).hexdigest()[:8]
    sid = f"{ts}-{short}"
    n = 1
    while (snapshots_dir(cfg) / sid).exists():
        n += 1
        sid = f"{ts}-{short}-{n}"
    return sid


def write_panels(con, pdir: Path) -> dict:
    """Dense panels from the snapshot's `prices` view (weekday rows)."""
    import polars as pl
    pdir.mkdir(parents=True, exist_ok=True)
    cols = ", ".join(PANEL_FIELDS)
    tbl = con.execute(f"SELECT date, ticker, {cols} FROM prices "
                      f"WHERE {_WEEKDAY}").to_arrow_table()
    n = tbl.num_rows
    if n == 0:
        raise SnapshotError("prices view is empty; no panels")
    # index dtype exactly as the old polars pivot produced it
    probe = (pl.from_arrow(tbl.slice(0, 1))
             .pivot(on="ticker", index="date", values="close")
             .to_pandas().set_index("date"))
    date_dtype = probe.index.dtype
    import pandas as pd
    dcol = pd.Series(tbl.column("date").to_pandas()).astype(date_dtype)
    dvals = dcol.to_numpy()
    dates = np.unique(dvals)
    tick = np.asarray(tbl.column("ticker").to_pylist(), dtype=object)
    tickers = sorted(set(tick.tolist()))
    tarr = np.asarray(tickers, dtype=object)
    di = np.searchsorted(dates, dvals)
    ti = np.searchsorted(tarr, tick)
    flat = di.astype(np.int64) * len(tickers) + ti
    if np.unique(flat).size != n:
        raise SnapshotError("duplicate (date, ticker) rows in prices")
    shape = (len(dates), len(tickers))
    present = np.zeros(shape, dtype=bool)
    present[di, ti] = True
    np.save(pdir / "present.npy", present)
    np.save(pdir / "dates.npy", dates)
    (pdir / "tickers.json").write_text(json.dumps(tickers))
    rowidx = np.arange(shape[0])[:, None]
    for f in PANEL_FIELDS:
        col = tbl.column(f)
        nulls = col.is_null().to_numpy(zero_copy_only=False)
        vals = col.to_numpy(zero_copy_only=False).astype(np.float64)
        raw = np.full(shape, np.nan)
        raw[di, ti] = vals
        valid = np.zeros(shape, dtype=bool)
        valid[di, ti] = ~nulls
        last = np.where(valid, rowidx, -1)
        np.maximum.accumulate(last, axis=0, out=last)
        ff = np.take_along_axis(raw, np.maximum(last, 0), axis=0)
        ff[last < 0] = np.nan
        np.save(pdir / f"{f}.npy", ff)
        np.save(pdir / f"valid_{f}.npy", valid)
        del raw, valid, last, ff
    return {"fields": list(PANEL_FIELDS), "shape": list(shape),
            "rows": int(n), "first_date": str(dates[0])[:10],
            "last_date": str(dates[-1])[:10], "date_dtype": str(date_dtype)}


def _assert_panels(con, info: dict) -> list[str]:
    problems = []
    n = con.execute(f"SELECT count(*) FROM prices WHERE {_WEEKDAY}").fetchone()[0]
    if int(n) != info["rows"]:
        problems.append(f"panel rows {info['rows']} != prices rows {n}")
    return problems


def _chmod_ro(path: Path) -> None:
    for dirpath, _dirs, files in os.walk(path):
        if Path(dirpath).name == "leases":
            continue
        for f in files:
            fp = os.path.join(dirpath, f)
            if not os.path.islink(fp):
                os.chmod(fp, 0o444)


def _flip_current(cfg: dict | None, snap_id: str) -> None:
    root = data_dir(cfg)
    tmp = root / f".current.{os.getpid()}.tmp"
    tmp.unlink(missing_ok=True)
    os.symlink(f"{SNAPSHOTS}/{snap_id}", tmp)
    os.replace(tmp, root / CURRENT)
    # legacy path for tools that hardcode data/catalog.db
    legacy = root / "catalog.db"
    want = f"{CURRENT}/{CATALOG}"
    if legacy.is_symlink() and os.readlink(legacy) == want:
        return
    if legacy.exists() and not legacy.is_symlink():
        backup = root / LEGACY_BACKUP
        if not backup.exists():
            os.rename(legacy, backup)
    for suffix in (".wal",):
        stale = root / f"catalog.db{suffix}"
        if stale.exists() and not stale.is_symlink():
            stale.unlink()
    tmp = root / f".catalog.db.{os.getpid()}.tmp"
    tmp.unlink(missing_ok=True)
    os.symlink(want, tmp)
    os.replace(tmp, legacy)


def build_snapshot(cfg: dict | None = None, full_refresh: bool = False,
                   log=print, run_freshness: bool = True,
                   gc_after: bool | None = None) -> dict:
    """Stage a snapshot, build it, assert, then atomically flip ``current``.

    Steps: validate specs -> regenerate dbt YAML -> reflink sources ->
    raw views (this snapshot's parquet) -> dbt build (ALPHA_ENGINE_DB =
    the staged catalog) -> column-contract + panel assertions -> panels ->
    JSON-LD -> manifest -> read-only -> flip ``current`` -> GC.
    Any failure removes the staged directory and leaves ``current``
    untouched. Returns {"ok", "snapshot_id", "rc", ...}.
    """
    from . import datasets as dss
    from . import dataset_manifest as dm
    import duckdb

    cfg = resolve_config(cfg)
    sc = storage_cfg(cfg)
    root = data_dir(cfg)
    t0 = time.perf_counter()
    with _build_lock(cfg, wait_s=sc["build_lock_wait_s"]) as got:
        if not got:
            raise SnapshotError("another snapshot build holds "
                                f"{snapshots_dir(cfg) / '.build.lock'}")
        # P4 severity: a failed block-severity source (prices, universe /
        # membership, FF factors + risk-free) stops the publish
        from .fetch.gate import blocking_failures
        blocked = blocking_failures(cfg)
        if blocked:
            raise SnapshotError("block-severity source(s) failed, current "
                                "snapshot kept: " + "; ".join(blocked))
        specs = dss.load_dataset_specs(cfg)
        problems = dss.check_spec_model_consistency(cfg, specs)
        if problems:
            raise SnapshotError("spec/model inconsistency:\n  "
                                + "\n  ".join(problems))
        dss.generate_dbt_yaml(specs, cfg)
        chash, fhash = code_hash(), config_hash(cfg)
        ihash = inputs_hash(root)
        sid = _new_id(cfg, ihash, chash, fhash)
        spath = snapshots_dir(cfg) / sid
        spath.mkdir(parents=True)
        (spath / BUILDING).write_text(str(os.getpid()))
        snap = Snapshot(sid, spath)
        result: dict = {"ok": False, "snapshot_id": sid, "rc": 1}
        try:
            log(f"snapshot {sid}: staging sources (reflink) ...")
            nfiles = _copy_sources(root, snap.parquet)
            views = dss.create_raw_views(cfg, db_path=snap.catalog,
                                         root=snap.parquet)
            log(f"snapshot {sid}: {nfiles} files, {len(views)} raw views; "
                "running dbt build ...")
            _fault("dbt")
            rc, output = dss.run_dbt("build", cfg, full_refresh=full_refresh,
                                     target_path=spath / "_dbt" / "target",
                                     log_path=spath / "_dbt" / "logs",
                                     db_path=snap.catalog)
            log(output[-4000:])
            if rc != 0:
                result["rc"] = rc
                raise SnapshotError(f"dbt build failed (rc={rc})")
            with _staged(cfg, snap):
                assertions = dss.check_relation_matches_specs(cfg, specs)
                if assertions is None:
                    raise SnapshotError("could not open the staged catalog "
                                        "to verify column contracts")
                if os.environ.get(FAULT_ENV, "").strip() == "assert":
                    assertions = [*assertions,
                                  f"injected failing assertion ({FAULT_ENV})"]
                if assertions:
                    log("column-contract violations:")
                    for p in assertions:
                        log(f"  - {p}")
                    raise SnapshotError("assertions failed: "
                                        + "; ".join(assertions))
                con = connect_catalog(snap.catalog)
                try:
                    pinfo = write_panels(con, snap.panels_dir)
                    pprob = _assert_panels(con, pinfo)
                finally:
                    con.close()
                if pprob:
                    raise SnapshotError("panel assertions failed: "
                                        + "; ".join(pprob))
                fresh_lines: list[str] = []
                if run_freshness:
                    frc, fout = dss.run_dbt(
                        "source freshness", cfg,
                        target_path=spath / "_dbt" / "target",
                        log_path=spath / "_dbt" / "logs",
                        db_path=snap.catalog)
                    fresh_lines = [ln.strip() for ln in fout.splitlines()
                                   if any(k in ln for k in
                                          ("PASS", "WARN", "ERROR"))]
                    for ln in fresh_lines:
                        log(ln)
                jsonld = dss.emit_catalog_jsonld(
                    specs, cfg, out_path=snap.parquet / "meta" / "catalog.jsonld")
                if (root / "meta").is_dir():   # legacy location
                    shutil.copy2(jsonld, root / "meta" / "catalog.jsonld")
                datasets = {}
                for name, spec in sorted(specs.items()):
                    datasets[name] = {
                        "layer": spec["layer"],
                        "schema_hash": dm.schema_hash(spec),
                        "coverage": dm.coverage_for_dataset(spec, cfg),
                    }
                marts = dss.marts_summary(cfg)
            _fault("manifest")
            shutil.rmtree(spath / "_dbt", ignore_errors=True)
            manifest = {
                "format": FORMAT_VERSION,
                "snapshot_id": sid,
                "created_at": datetime.now(timezone.utc).isoformat(
                    timespec="seconds").replace("+00:00", "Z"),
                "code": {"hash": chash, **_git_info()},
                "config_hash": fhash,
                "inputs_hash": ihash,
                "data_root": str(root),
                "files": nfiles,
                "datasets": datasets,
                "panels": pinfo,
                "build": {"seconds": round(time.perf_counter() - t0, 2),
                          "dbt_rc": 0, "full_refresh": bool(full_refresh),
                          "assertions": "passed",
                          "source_freshness": fresh_lines,
                          "pid": os.getpid()},
            }
            (spath / MANIFEST).write_text(json.dumps(manifest, indent=1,
                                                     default=str))
            snap.leases_dir.mkdir(exist_ok=True)
            _chmod_ro(spath)
            (spath / BUILDING).unlink()
            if sc["prewarm"]:
                # readers switch to this snapshot at the flip: have its hot
                # files in the page cache first (P2, P1 post-flip PSI peak)
                warm = prewarm(snap, rate_mb_s=sc["prewarm_rate_mb_s"])
                result["prewarm"] = warm
                log(f"snapshot {sid}: pre-warmed {warm['mb']} MB in "
                    f"{warm['seconds']} s")
            # P3: answer the most frequent recent calls on this snapshot
            # now, serially, so the flip does not start with a burst of
            # concurrent cache misses (P1/P2 post-flip PSI peak)
            from .cache_warm import warm as _warm_cache
            result["cache_warm"] = _warm_cache(snap, cfg, log=log)
            _fault("flip")
            _flip_current(cfg, sid)
            log(f"current -> {SNAPSHOTS}/{sid}")
            result.update(ok=True, rc=0, marts=marts,
                          seconds=manifest["build"]["seconds"])
        except BaseException as e:
            _rmtree(spath)
            result["error"] = f"{type(e).__name__}: {e}"
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            log(f"snapshot build failed; current unchanged: {result['error']}")
            return result
    gc_after = sc["gc_on_build"] if gc_after is None else gc_after
    if gc_after:
        try:
            g = gc(cfg)
            result["gc_removed"] = g["removed"]
        except Exception as e:  # noqa: BLE001 - GC never fails a build
            result["gc_error"] = str(e)
    return result


@contextlib.contextmanager
def _staged(cfg: dict | None, snap: Snapshot) -> Iterator[Snapshot]:
    """Pin a staged (not yet complete) snapshot for builder-side reads."""
    token = _PIN.set((_root_key(cfg), snap))
    try:
        yield snap
    finally:
        _PIN.reset(token)


def publish(cfg: dict | None = None, log=print) -> dict:
    """Build + flip a snapshot from the current source tree (used by the
    write paths that used to just recreate views: `refresh`,
    `datasets sync`, post-refresh syncs, MCP `refresh_data`)."""
    res = build_snapshot(cfg, log=log, run_freshness=False)
    if not res.get("ok"):
        raise SnapshotError(res.get("error") or "snapshot build failed")
    return res
