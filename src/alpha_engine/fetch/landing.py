"""Landing zone: every raw answer a source run received, append-only.

Layout (``data/landing``, never copied into snapshots)::

    <source>/objects/<sha256>            payload bytes, written once
    <source>/<YYYY-MM-DD>/manifest.jsonl  one line per answer, in order:
        {seq, key, request, status, sha256, bytes, error, kind, ts, landed}
    <source>/<YYYY-MM-DD>/<seq>-<slug>    hardlink to the object (browsable)
    _status/<source>.json                 last run result (gate, contract)

Dedupe: an identical payload is stored once (``objects/``) and only
hard-linked again, so a daily re-download of an unchanged file costs no
space. Caps (``fetch.landing`` in config.yaml): payloads above
``max_payload_mb`` are recorded but not stored; date directories older
than ``keep_days`` and, oldest first, beyond ``max_source_mb`` per source
are pruned after each run (today's never), then orphaned objects.
Request headers are never written (secrets live there).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from .client import Reply

STATUS_DIR = "_status"
_SLUG = re.compile(r"[^A-Za-z0-9._=-]+")


def landing_root(cfg: dict | None = None) -> Path:
    from ..config import data_dir
    return data_dir(cfg) / "landing"


def landing_cfg(cfg: dict | None) -> dict:
    lc = dict(((cfg or {}).get("fetch") or {}).get("landing") or {})
    lc.setdefault("enabled", True)
    lc.setdefault("max_payload_mb", 256)
    lc.setdefault("max_source_mb", 2048)
    lc.setdefault("keep_days", 30)
    return lc


def _slug(desc: str) -> str:
    s = desc.split("://", 1)[-1]
    return _SLUG.sub("_", s)[:80].strip("_") or "payload"


class LandingWriter:
    def __init__(self, root: Path, source: str, cfg_l: dict,
                 max_payload_mb: float | None = None) -> None:
        self.src_dir = root / source
        self.day = datetime.now().strftime("%Y-%m-%d")
        self.dir = self.src_dir / self.day
        self.objects = self.src_dir / "objects"
        cap_mb = float(cfg_l.get("max_payload_mb", 256))
        if max_payload_mb is not None:
            cap_mb = min(cap_mb, float(max_payload_mb))
        self.max_bytes = int(cap_mb * 1024 * 1024)
        self._lock = threading.Lock()
        self.files = 0
        self.bytes = 0          # new bytes stored
        self.deduped = 0        # answers whose payload was already stored
        self.oversize = 0
        self._seq = None

    def _next_seq(self) -> int:
        if self._seq is None:
            self.dir.mkdir(parents=True, exist_ok=True)
            self.objects.mkdir(parents=True, exist_ok=True)
            man = self.dir / "manifest.jsonl"
            self._seq = sum(1 for _ in man.open()) if man.exists() else 0
        self._seq += 1
        return self._seq

    def put(self, key: str, desc: str, reply: Reply) -> None:
        content = reply.content or b""
        sha = hashlib.sha256(content).hexdigest() if content else None
        with self._lock:
            seq = self._next_seq()
            rec = {"seq": seq, "key": key, "request": desc,
                   "status": reply.status, "error": reply.error,
                   "kind": (reply.headers or {}).get("x-kind"),
                   "sha256": sha, "bytes": len(content),
                   "ts": datetime.now(timezone.utc).isoformat(
                       timespec="seconds"), "landed": False}
            retry_after = (reply.headers or {}).get("Retry-After")
            if retry_after:
                rec["retry_after"] = retry_after
            if content and len(content) <= self.max_bytes:
                obj = self.objects / sha
                if obj.exists():
                    self.deduped += 1
                else:
                    tmp = obj.with_suffix(".tmp")
                    tmp.write_bytes(content)
                    os.replace(tmp, obj)
                    self.files += 1
                    self.bytes += len(content)
                link = self.dir / f"{seq:05d}-{_slug(desc)}"
                try:
                    os.link(obj, link)
                except FileExistsError:
                    pass
                except OSError:            # no hardlinks: keep the object only
                    pass
                rec["landed"] = True
            elif content:
                self.oversize += 1
            with open(self.dir / "manifest.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")

    def stats(self) -> dict:
        return {"dir": str(self.dir), "new_files": self.files,
                "new_bytes": self.bytes, "deduped": self.deduped,
                "oversize": self.oversize}


def _tree_bytes(p: Path) -> int:
    """Unique bytes under a source dir (objects count once)."""
    obj = p / "objects"
    return sum(f.stat().st_size for f in obj.iterdir()) if obj.is_dir() \
        else 0


def prune(root: Path, source: str, cfg_l: dict) -> list[str]:
    """Enforce keep_days and max_source_mb; never today's directory."""
    src = root / source
    if not src.is_dir():
        return []
    today = datetime.now().strftime("%Y-%m-%d")
    days = sorted(d for d in src.iterdir()
                  if d.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d.name))
    removed = []
    cutoff = (datetime.now().date().toordinal() - int(cfg_l["keep_days"]))
    for d in days:
        if d.name == today:
            continue
        if datetime.strptime(d.name, "%Y-%m-%d").date().toordinal() < cutoff:
            shutil.rmtree(d, ignore_errors=True)
            removed.append(d.name)
    _gc_objects(src)
    cap = float(cfg_l["max_source_mb"]) * 1024 * 1024
    for d in [d for d in days if d.exists() and d.name != today]:
        if _tree_bytes(src) <= cap:
            break
        shutil.rmtree(d, ignore_errors=True)
        removed.append(d.name)
        _gc_objects(src)
    return removed


def _gc_objects(src: Path) -> None:
    """Drop objects no date directory links to any more."""
    obj = src / "objects"
    if not obj.is_dir():
        return
    for f in obj.iterdir():
        try:
            if f.stat().st_nlink <= 1 and f.suffix != ".tmp":
                f.unlink()
        except FileNotFoundError:
            pass


# ------------------------------------------------------------- replay
class Replay:
    """Serves a source's landed answers by request key, in order (the
    same request asked twice gets the answers it got live, then the last
    one again). ``root`` = a landing root; the newest day wins."""

    def __init__(self, root: Path, source: str, day: str | None = None):
        src = Path(root) / source
        days = sorted(d for d in src.iterdir() if d.is_dir()
                      and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d.name)) \
            if src.is_dir() else []
        if day:
            days = [d for d in days if d.name == day]
        self.answers: dict[str, deque] = {}
        self._last: dict[str, Reply] = {}
        self._lock = threading.Lock()
        if not days:
            return
        d = days[-1]
        for line in (d / "manifest.jsonl").read_text().splitlines():
            rec = json.loads(line)
            content = b""
            if rec.get("sha256"):
                obj = src / "objects" / rec["sha256"]
                content = obj.read_bytes() if obj.exists() else b""
            hdrs = {}
            if rec.get("kind"):
                hdrs["x-kind"] = rec["kind"]
            if rec.get("retry_after"):
                hdrs["Retry-After"] = rec["retry_after"]
            rep = Reply(int(rec.get("status") or 0), content, hdrs,
                        rec.get("error"))
            self.answers.setdefault(rec["key"], deque()).append(rep)

    def get(self, key: str, desc: str) -> Reply:
        with self._lock:
            q = self.answers.get(key)
            if q:
                rep = q.popleft()
                self._last[key] = rep
                return rep
            if key in self._last:
                return self._last[key]
        return Reply(0, b"", {}, error=f"not in landing: {desc}")


def replay_root() -> Path | None:
    v = os.environ.get("ALPHA_ENGINE_FETCH_REPLAY", "").strip()
    return Path(v) if v else None


def has_payloads(data_root: Path, sc: dict | None = None) -> bool:
    """True when a run under ``data_root`` landed any answer."""
    root = Path(data_root) / "landing"
    return root.is_dir() and any(root.glob("*/*/manifest.jsonl"))


# ------------------------------------------------------------- status
def write_status(cfg: dict | None, result: dict) -> None:
    d = landing_root(cfg) / STATUS_DIR
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{result['source']}.json.tmp"
    tmp.write_text(json.dumps(result, indent=1, default=str))
    os.replace(tmp, d / f"{result['source']}.json")


def read_statuses(cfg: dict | None = None) -> dict[str, dict]:
    d = landing_root(cfg) / STATUS_DIR
    out = {}
    if d.is_dir():
        for f in sorted(d.glob("*.json")):
            try:
                out[f.stem] = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
    return out
