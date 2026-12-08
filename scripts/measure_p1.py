"""P1a measurement harness: shared panel pages + snapshot build cost.

    # 4 concurrent readers holding full-history panels (all six fields):
    .venv/bin/python scripts/measure_p1.py share --data <store clone> [--n 4]
    # snapshot build (`alpha-engine build --skip-ingest`) wall + peak RSS:
    .venv/bin/python scripts/measure_p1.py build --data <store clone>

`share` starts N fresh interpreters; each loads ``load_price_panels``
(snapshot basis, full history, OPEN..VOLUME), touches every value, then
waits while the parent reads ``/proc/<pid>/smaps_rollup`` (Rss, Pss,
Shared_*, Private_*). On a snapshot store the panels are file-backed
read-only mmaps: their pages appear as Shared_Clean and Pss splits them
across readers. On a legacy store (no ``current``) each process pivots its
own private copy. Run one scenario at a time.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import textwrap
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHILD = textwrap.dedent(r'''
    import os, sys, time
    import numpy as np
    from alpha_engine.factor_lab import load_price_panels
    from alpha_engine.store import pinned
    ready = sys.argv[1]
    with pinned() as snap:
        panels, prices, _ = load_price_panels(universe_basis="snapshot")
        total = sum(float(np.nansum(f.to_numpy())) for f in panels.values())
    open(ready, "w").write(f"{snap.id if snap else None} {total}")
    time.sleep(600)
''')


def smaps(pid: int) -> dict:
    out = {}
    with open(f"/proc/{pid}/smaps_rollup") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 3 and parts[2] == "kB":
                out[parts[0].rstrip(":")] = int(parts[1]) / 1024.0
    return out


def share(data: str, n: int) -> dict:
    env = dict(os.environ, ALPHA_ENGINE_DATA_DIR=os.path.abspath(data),
               PYTHONPATH=os.path.join(ROOT, "src"), PYTHONWARNINGS="ignore",
               ALPHA_ENGINE_OPS_LOG="off")
    tmp = os.path.join(ROOT, ".golden_scratch", f"measure-p1-{os.getpid()}")
    os.makedirs(tmp, exist_ok=True)
    procs = []
    for i in range(n):
        procs.append(subprocess.Popen(
            [sys.executable, "-c", CHILD, os.path.join(tmp, f"ready{i}")],
            env=env))
    try:
        deadline = time.time() + 600
        while not all(os.path.exists(os.path.join(tmp, f"ready{i}"))
                      for i in range(n)):
            if time.time() > deadline or any(p.poll() is not None
                                             for p in procs):
                raise RuntimeError("reader failed")
            time.sleep(0.2)
        time.sleep(0.5)
        rows = [{"pid": p.pid, **{k: round(v, 1) for k, v in smaps(p.pid).items()
                                  if k in ("Rss", "Pss", "Shared_Clean",
                                           "Private_Clean", "Private_Dirty",
                                           "Pss_File", "Pss_Anon")}}
                for p in procs]
        snap = open(os.path.join(tmp, "ready0")).read().split()[0]
    finally:
        for p in procs:
            p.kill()
            p.wait()
        for i in range(n):
            try:
                os.remove(os.path.join(tmp, f"ready{i}"))
            except OSError:
                pass
        os.rmdir(tmp)
    tot = {k: round(sum(r.get(k, 0) for r in rows), 1)
           for k in ("Rss", "Pss", "Shared_Clean", "Private_Dirty")}
    return {"snapshot": snap, "n": n, "per_process": rows, "total": tot}


def build(data: str) -> dict:
    env = dict(os.environ, ALPHA_ENGINE_DATA_DIR=os.path.abspath(data))
    t0 = time.perf_counter()
    proc = subprocess.run([os.path.join(ROOT, ".venv", "bin", "alpha-engine"),
                           "build", "--skip-ingest"], env=env,
                          capture_output=True, text=True, timeout=2400)
    wall = time.perf_counter() - t0
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    sid = None
    for line in proc.stdout.splitlines():
        if '"snapshot_id"' in line:
            sid = line.split(":", 1)[1].strip().strip('",')
    return {"rc": proc.returncode, "wall_s": round(wall, 1),
            "peak_rss_mb_largest_process": round(ru.ru_maxrss / 1024, 1),
            "snapshot_id": sid}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["share", "build"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    out = share(a.data, a.n) if a.what == "share" else build(a.data)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
