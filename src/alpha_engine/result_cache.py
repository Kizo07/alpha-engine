"""Content-addressed tool-result cache for alpha-engined (v2 P1b).

Key = sha256 over canonical JSON of::

    {tool, params (kb_hashing.canonical_json), snapshot, code_hash,
     config_hash, lock_hash (uv.lock), env (python + prefix)}

``snapshot`` is the snapshot's content identity (P3c, ``data_id``): its
manifest's format, ``inputs_hash`` (source tree), build code hash and
config hash. A rebuild over unchanged inputs with unchanged code keeps
every key, so the flip does not start with a burst of misses; any data
or build-code change gives new keys. Ops whose answers name the snapshot
(``SNAPSHOT_NAMED``) keep the snapshot id.

No calendar date (P3, F18): every op's default window / PIT tail
resolves "today" from the pinned snapshot's data end (``OpContext.as_of``),
so a result is a function of the key alone; freshness (``engine_status``)
is never cached. Values are JSON files ``<data>/cache/results/<k[:2]>/<k>.json``
holding the MCP result (content blocks, structuredContent, meta), written
atomically; reads bump the file mtime and the oldest files are evicted
when the directory exceeds ``max_mb`` (LRU by mtime).

Policy (``cacheable`` / ``storable``), declared per op in the ``@op``
registry (``cacheable=``, ``artifacts=``, ``cost="write"``):

* never: write ops, non-cacheable ops (``engine_status``: status/
  freshness), errors (``isError`` results, raised calls, answers carrying
  ``_meta.alpha_engine.error_kind``, and text answers that are not JSON or
  are a JSON object with an ``error`` key), calls without a snapshot;
* artifact ops (charts, reports) are served from cache only while every
  artifact path they name still exists.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any


def _spec(tool: str):
    from .core.registry import get
    return get(tool)


def _sha_file(p: Path) -> str:
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return "missing"


def _canonical(params: Any) -> str:
    try:
        from .kb_hashing import canonical_json
        return canonical_json(params or {})
    except Exception:  # noqa: BLE001 - non-canonical values still key
        return json.dumps(params or {}, sort_keys=True, default=str,
                          separators=(",", ":"))


#: ops whose answers name the snapshot they ran on (``sql``,
#: ``describe``): always keyed by snapshot id, never by content identity
SNAPSHOT_NAMED = frozenset({"sql", "describe"})


class ResultCache:
    def __init__(self, root: Path, max_mb: float = 1024.0,
                 enabled: bool = True, content_keys: bool = True):
        from .config import ROOT
        from .store import code_hash
        self.root = Path(root)
        self.enabled = bool(enabled)
        self.content_keys = bool(content_keys)
        self._data_ids: dict[str, str] = {}
        self.max_bytes = int(float(max_mb) * 2**20)
        self.code = code_hash()
        self.lock_hash = _sha_file(ROOT / "uv.lock")
        self.env = f"{sys.version.split()[0]}|{sys.prefix}"
        self._cfg_stat: tuple | None = None
        self._cfg_hash = ""
        self._lock = threading.Lock()
        self._bytes = 0
        self.hits = self.misses = self.stores = self.evictions = 0
        if self.enabled:
            self.root.mkdir(parents=True, exist_ok=True)
            self._bytes = sum(p.stat().st_size for p in self._files())

    # ----------------------------------------------------------- keys
    def config_hash(self) -> str:
        from .config import ROOT
        p = ROOT / "config.yaml"
        try:
            st = p.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            sig = None
        if sig != self._cfg_stat:
            from .store import config_hash
            try:
                self._cfg_hash = config_hash()
            except Exception:  # noqa: BLE001
                self._cfg_hash = "unreadable"
            self._cfg_stat = sig
        return self._cfg_hash

    def data_id(self, snapshot_id: str) -> str:
        """With ``content_keys``: the snapshot's content identity -- its
        manifest's (format, inputs_hash, build code hash, config hash) --
        so a rebuild over unchanged inputs keeps every key (P3c); else, or
        when the manifest lacks any of them, the snapshot id itself."""
        if not self.content_keys:
            return snapshot_id
        got = self._data_ids.get(snapshot_id)
        if got is None:
            got = snapshot_id
            try:
                from .store import get_snapshot
                m = get_snapshot(snapshot_id).manifest()
                parts = [m.get("format"), m.get("inputs_hash"),
                         (m.get("code") or {}).get("hash"),
                         m.get("config_hash")]
                if all(parts):
                    got = "content:" + hashlib.sha256(json.dumps(
                        parts).encode()).hexdigest()
            except Exception:  # noqa: BLE001 - unknown snapshot: its id
                pass
            self._data_ids[snapshot_id] = got
        return got

    def key(self, tool: str, params: dict, snapshot_id: str) -> str:
        sid = snapshot_id if tool in SNAPSHOT_NAMED \
            else self.data_id(snapshot_id)
        doc = {"tool": tool, "params": _canonical(params),
               "snapshot_id": sid, "code_hash": self.code,
               "config_hash": self.config_hash(), "lock_hash": self.lock_hash,
               "env": self.env}
        return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def cacheable(tool: str) -> bool:
        spec = _spec(tool)
        return spec is not None and spec.cacheable and spec.cost != "write"

    # ----------------------------------------------------------- files
    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def _files(self):
        return (p for p in self.root.glob("*/*.json") if p.is_file())

    @staticmethod
    def _artifacts(text: str) -> list[str]:
        try:
            doc = json.loads(text)
        except ValueError:
            return []
        out: list[str] = []
        if isinstance(doc, dict):
            if isinstance(doc.get("path"), str):
                out.append(doc["path"])
            pngs = doc.get("pngs")
            if isinstance(pngs, list):
                out += [p for p in pngs if isinstance(p, str)]
            elif isinstance(pngs, dict):
                out += [p for p in pngs.values() if isinstance(p, str)]
        return out

    @staticmethod
    def storable(tool: str, result) -> bool:
        """Only clean JSON answers are cached (see module doc)."""
        if getattr(result, "is_error", False):
            return False
        ae = (getattr(result, "meta", None) or {}).get("alpha_engine")
        if isinstance(ae, dict) and ae.get("error_kind"):
            return False
        content = getattr(result, "content", None) or []
        if not content or getattr(content[0], "type", "") != "text":
            return False
        try:
            doc = json.loads(content[0].text)
        except (ValueError, TypeError):
            return False
        if isinstance(doc, dict) and "error" in doc:
            return False
        return isinstance(doc, (dict, list))

    def get(self, key: str, tool: str):
        """Cached ToolResult or None."""
        if not self.enabled:
            return None
        p = self._path(key)
        try:
            doc = json.loads(p.read_text())
        except (OSError, ValueError):
            self.misses += 1
            return None
        try:
            res = _from_doc(doc)
        except Exception:  # noqa: BLE001 - corrupt / older format
            self._drop(p)
            self.misses += 1
            return None
        spec = _spec(tool)
        if spec is not None and spec.artifacts:
            text = res.content[0].text if res.content else ""
            if not all(os.path.exists(a) for a in self._artifacts(text)):
                self._drop(p)
                self.misses += 1
                return None
        try:
            os.utime(p)
        except OSError:
            pass
        self.hits += 1
        return res

    def put(self, key: str, tool: str, result) -> bool:
        if not self.enabled or not self.storable(tool, result):
            return False
        doc = _to_doc(tool, result)
        data = json.dumps(doc, separators=(",", ":")).encode()
        p = self._path(key)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(f".{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_bytes(data)
            old = p.stat().st_size if p.exists() else 0
            os.replace(tmp, p)
        except OSError:
            return False
        with self._lock:
            self._bytes += len(data) - old
            self.stores += 1
            over = self._bytes > self.max_bytes
        if over:
            self.evict()
        return True

    def _drop(self, p: Path) -> None:
        try:
            size = p.stat().st_size
            p.unlink()
            with self._lock:
                self._bytes -= size
        except OSError:
            pass

    def evict(self) -> int:
        """Remove least-recently-used files until under 90 % of the cap."""
        with self._lock:
            files = []
            for p in self._files():
                try:
                    st = p.stat()
                except OSError:
                    continue
                files.append((st.st_mtime, st.st_size, p))
            total = sum(f[1] for f in files)
            target = int(self.max_bytes * 0.9)
            n = 0
            for _mt, size, p in sorted(files, key=lambda f: f[0]):
                if total <= target:
                    break
                try:
                    p.unlink()
                    total -= size
                    n += 1
                except OSError:
                    pass
            self._bytes = total
            self.evictions += n
            return n

    def stats(self) -> dict:
        return {"enabled": self.enabled, "dir": str(self.root),
                "bytes": self._bytes, "max_bytes": self.max_bytes,
                "hits": self.hits, "misses": self.misses,
                "stores": self.stores, "evictions": self.evictions}


def _to_doc(tool: str, res) -> dict:
    meta = dict(res.meta or {})
    meta.pop("alpha_engine", None)
    return {"v": 1, "tool": tool, "stored_at": time.time(),
            "content": [c.model_dump(mode="json", by_alias=True,
                                     exclude_none=True) for c in res.content],
            "structured_content": res.structured_content,
            "meta": meta or None}


def _from_doc(doc: dict):
    from fastmcp.tools import ToolResult
    from mcp.types import ContentBlock
    from pydantic import TypeAdapter
    blocks = TypeAdapter(list[ContentBlock]).validate_python(doc["content"])
    return ToolResult(content=blocks,
                      structured_content=doc.get("structured_content"),
                      meta=doc.get("meta"))
