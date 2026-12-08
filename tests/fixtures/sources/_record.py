"""Record ``expected/`` for every scenario from the CURRENT code (dev tool).

Run once on the pre-P4 tree (e445d44) to capture the legacy fetchers'
outputs; the parity test then holds the declarative engine to them.

    .venv/bin/python tests/fixtures/sources/_record.py [scenario ...]
"""
from __future__ import annotations

import json
import logging
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))           # tests/
sys.path.insert(0, str(HERE.parents[2] / "src"))

import source_harness as sh  # noqa: E402


def main(names: list[str]) -> None:
    logging.basicConfig(level=logging.ERROR)
    for name in names or sh.scenarios():
        sc = sh.load_scenario(name)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "data"
            summary = sh.run_scenario(sc, root)
            exp = sc["dir"] / "expected"
            shutil.rmtree(exp, ignore_errors=True)
            exp.mkdir()
            changed = sh.changed_files(sc, root)
            for rel, p in changed.items():
                dst = exp / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
            (exp / "summary.json").write_text(
                json.dumps(summary, indent=1, sort_keys=True) + "\n")
            print(f"{name:<18} files={sorted(changed)} summary={summary}")


if __name__ == "__main__":
    main(sys.argv[1:])
