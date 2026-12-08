"""Diff two recorded corpora (default: uv vs conda) -> markdown summary.

    .venv/bin/python tests/golden/envdiff.py [--a uv] [--b conda] [--detail CASE]

Uses the default tolerances (rel 1e-9 / abs 1e-12) and NOT the intended-diff
register: every difference between the environments is reported.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from golden import harness  # noqa: E402


def _bucket(path: str) -> str:
    parts = path.split(".")
    keep = []
    for p in parts:
        keep.append("#" if p.isdigit() else p)
    return ".".join(keep[:7])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="uv")
    ap.add_argument("--b", default="conda")
    ap.add_argument("--detail", default=None, help="print all diffs of one case")
    args = ap.parse_args()
    da, db = harness.CORPUS_DIR / args.a, harness.CORPUS_DIR / args.b
    rules = harness.Rules(tolerances={}, intended={}, use_files=False)
    names = sorted(p.name for p in da.glob("*.json") if not p.name.startswith("_"))
    rows = []
    same = 0
    for name in names:
        pb = db / name
        ra = json.loads((da / name).read_text())
        if not pb.exists():
            rows.append((ra["case_id"], "missing in " + args.b, "", "", ""))
            continue
        rb = json.loads(pb.read_text())
        diffs = harness.compare_records(ra, rb, rules)
        if args.detail and ra["case_id"] == args.detail:
            for d in diffs:
                print(d.short(300))
        if not diffs:
            same += 1
            continue
        kinds = Counter(d.kind for d in diffs)
        rels = [r for r in (harness.numeric_rel(d) for d in diffs) if r is not None]
        buckets = Counter(_bucket(d.path) for d in diffs)
        top = ", ".join(f"`{b}`×{n}" for b, n in buckets.most_common(3))
        rows.append((ra["case_id"], str(len(diffs)),
                     " ".join(f"{k}:{v}" for k, v in sorted(kinds.items())),
                     f"{max(rels):.2e}" if rels else "-", top))
    if args.detail:
        return 0
    print(f"identical: {same}/{len(names)}; differing: {len(rows)}\n")
    print("| case | #diffs | kinds | max rel (numeric) | top paths |")
    print("|---|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join(r) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
