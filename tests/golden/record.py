"""Record the golden corpus for the current interpreter's environment.

    # uv env (reference corpus for the parity test)
    .venv/bin/python tests/golden/record.py
    # conda env (comparison corpus; nothing is installed into conda:
    # time-machine comes from a side directory on PYTHONPATH)
    PYTHONPATH=$PWD/src:$PWD/.golden_deps/py312 \
        /opt/anaconda/envs/alpha_engine/bin/python tests/golden/record.py
    # subset / dry comparison
    .venv/bin/python tests/golden/record.py --only 'mcp.run_param_sweep.*'
    .venv/bin/python tests/golden/record.py --check   # compare, don't write

Writes ``tests/golden/corpus/<env>/<case_id>.json`` plus ``_manifest.json``
(versions, per-case runtime). A full run (no ``--only``) also deletes
corpus files of cases that no longer exist. The process re-execs itself with
``PYTHONHASHSEED=0`` so set iteration order is reproducible.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
import time
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parents[1]


def main() -> int:
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable, *sys.argv])
    sys.path.insert(0, str(TESTS_DIR))
    from golden import cases, harness

    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=None, help="corpus label (default: auto)")
    ap.add_argument("--only", action="append", default=[],
                    help="case-id glob (repeatable)")
    ap.add_argument("--check", action="store_true",
                    help="compare against the existing corpus instead of writing")
    args = ap.parse_args()

    env = args.env or harness.env_name()
    out_dir = harness.CORPUS_DIR / env
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = [c for c in cases.ALL_CASES
                if not args.only or any(fnmatch.fnmatchcase(c.id, g)
                                        for g in args.only)]
    cases.by_id()  # duplicate-id guard
    ws = harness.Workspace(f"record-{env}")
    rules = harness.Rules()
    timings: dict[str, float] = {}
    n_fail = 0
    t_all = time.perf_counter()
    try:
        for i, case in enumerate(selected, 1):
            t0 = time.perf_counter()
            rec = harness.run_case(case, ws)
            dt = time.perf_counter() - t0
            timings[case.id] = round(dt, 2)
            status = ""
            if args.check:
                exp = harness.load_record(env, case.id)
                if exp is None:
                    status = "NOT-RECORDED"
                    n_fail += 1
                else:
                    bad = harness.failing(harness.compare_records(exp, rec, rules))
                    status = "ok" if not bad else f"DIFF({len(bad)})"
                    if bad:
                        n_fail += 1
                        for d in bad[:5]:
                            print("   ", d.short(120).replace("\n", "\n    "))
            else:
                harness.corpus_path(env, case.id).write_text(harness.dumps(rec))
            flag = ""
            res = rec["result"]
            if isinstance(res, dict) and (res.get("is_error") or res.get("raised")
                                          or res.get("returncode")):
                flag = " (error-path)"
            print(f"[{i:3d}/{len(selected)}] {dt:6.1f}s {case.id}{flag} {status}",
                  flush=True)
    finally:
        ws.close()
    total = time.perf_counter() - t_all
    if not args.check:
        if not args.only:
            keep = {f"{c.id}.json" for c in cases.ALL_CASES}
            for p in out_dir.glob("*.json"):
                if p.name not in keep and p.name != "_manifest.json":
                    p.unlink()
        man_path = out_dir / "_manifest.json"
        man = json.loads(man_path.read_text()) if man_path.exists() else {}
        man.update({"env": env, "frozen_at": harness.FROZEN_AT,
                    "tz": harness.FROZEN_TZ, "versions": harness.env_versions()})
        man.setdefault("timings_s", {}).update(timings)
        man["timings_s"] = {k: man["timings_s"][k] for k in sorted(man["timings_s"])
                            if k in {c.id for c in cases.ALL_CASES}}
        man["n_cases"] = len(man["timings_s"])
        if not args.only:
            man["last_full_run_s"] = round(total, 1)
        man_path.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    print(f"{len(selected)} cases in {total:.1f}s -> {out_dir}"
          + (f"; {n_fail} differing" if args.check else ""))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
