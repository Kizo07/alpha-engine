from __future__ import annotations

import os
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _frozen(*_a, **_k):
    raise TypeError("configuration is frozen: load it in the shell and "
                    "pass a modified copy (dict(cfg)) explicitly")


class FrozenList(list):
    """Read-only list (still a ``list``: isinstance / JSON / equality)."""
    __slots__ = ()
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _frozen
    append = extend = insert = pop = remove = clear = sort = reverse = _frozen

    def __reduce__(self):
        return (FrozenList, (list(self),))

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


class Config(dict):
    """Deep-frozen configuration mapping (still a ``dict``: ``cfg["x"]``,
    ``cfg.get``, ``json.dumps`` and ``{**cfg}`` copies all work). Loaded
    once by the shell (CLI / op adapter / daemon / scripts) and passed
    explicitly; computation modules never load it themselves."""
    __slots__ = ()
    __setitem__ = __delitem__ = __ior__ = _frozen
    clear = pop = popitem = setdefault = update = _frozen

    def __reduce__(self):
        return (Config, (dict(self),))

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


def freeze(obj):
    """Deep-freeze plain YAML data (dicts -> Config, lists -> FrozenList)."""
    if isinstance(obj, Config):
        return obj
    if isinstance(obj, dict):
        return Config({k: freeze(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)) and not isinstance(obj, FrozenList):
        return FrozenList(freeze(v) for v in obj)
    return obj


_CACHE: dict[str, tuple[tuple[int, int], Config]] = {}


def load_config(path: str | Path | None = None) -> Config:
    """The frozen configuration (shell use only). Parsed once per file
    version (path, mtime, size) and shared: every caller gets the same
    immutable object."""
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    st = cfg_path.stat()
    sig = (st.st_mtime_ns, st.st_size)
    key = str(cfg_path.resolve())
    hit = _CACHE.get(key)
    if hit is not None and hit[0] == sig:
        return hit[1]
    with open(cfg_path) as f:
        cfg = freeze(yaml.safe_load(f) or {})
    _CACHE[key] = (sig, cfg)
    return cfg


def resolve_config(cfg: dict | None = None) -> dict:
    """Boundary resolver for public library functions that keep their
    historical ``cfg=None`` default (other projects call them without a
    config): the explicit ``cfg`` when given, else the shell's frozen
    config. Internal code passes ``cfg`` explicitly."""
    return cfg if cfg else load_config()


# Optional override of the data root (absolute path, or relative to ROOT).
# Unset/empty -> config.yaml `data_dir` (default behaviour). Used by the
# golden-parity harness to point the engine at a frozen copy of the store.
DATA_DIR_ENV = "ALPHA_ENGINE_DATA_DIR"


def data_dir(cfg: dict | None = None) -> Path:
    override = os.environ.get(DATA_DIR_ENV, "").strip()
    if override:
        d = ROOT / Path(override).expanduser()
    else:
        d = ROOT / resolve_config(cfg)["data_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def prices_dir(cfg: dict | None = None) -> Path:
    d = data_dir(cfg) / "prices"
    d.mkdir(parents=True, exist_ok=True)
    return d


def meta_dir(cfg: dict | None = None) -> Path:
    d = data_dir(cfg) / "meta"
    d.mkdir(parents=True, exist_ok=True)
    return d


def catalog_path(cfg: dict | None = None) -> Path:
    return data_dir(cfg) / "catalog.db"


def _store_bytes(root: Path) -> int:
    """Physical-ish footprint of the data root: regular files, symlinks
    not followed (``current``, legacy ``catalog.db``), and each snapshot's
    ``parquet/`` tree skipped -- it is a reflink copy of the source tree
    and shares its extents, so only catalog/panels/manifest count."""
    total = 0
    snaps = root / "snapshots"
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        if here.parent == snaps:
            dirnames[:] = [d for d in dirnames if d != "parquet"]
        for f in filenames:
            fp = here / f
            try:
                st = fp.lstat()
            except OSError:
                continue
            if not fp.is_symlink():
                total += st.st_size
    return total


def check_storage_budget(cfg: dict | None = None) -> dict:
    cfg = resolve_config(cfg)
    total = _store_bytes(data_dir(cfg))
    gb = total / 1e9
    return {
        "used_gb": round(gb, 3),
        "budget_gb": cfg["storage"]["budget_gb"],
        "warn_threshold_gb": cfg["storage"]["warn_threshold_gb"],
        "ok": gb < cfg["storage"]["warn_threshold_gb"],
    }
