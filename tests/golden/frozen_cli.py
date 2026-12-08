"""Run ``alpha_engine.cli.main(argv)`` under the golden frozen clock.

Used by the golden harness for CLI cases (the clock freeze must happen in
the child process). Usage: ``python tests/golden/frozen_cli.py <cli args>``.
"""
from __future__ import annotations

import sys
import warnings
from datetime import datetime

FROZEN_AT = "2026-11-17T12:00:00-06:00"  # keep in sync with harness.FROZEN_AT


def main() -> int:
    import time_machine
    warnings.filterwarnings("ignore")
    with time_machine.travel(datetime.fromisoformat(FROZEN_AT), tick=False):
        from alpha_engine.cli import main as cli_main
        rc = cli_main(sys.argv[1:])
    sys.stdout.flush()
    return int(rc or 0)


if __name__ == "__main__":
    sys.exit(main())
