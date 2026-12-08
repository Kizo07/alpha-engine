"""Run ``alpha-engined`` under the golden frozen clock (``GOLDEN_VIA=daemon``).

Started by ``harness.GoldenDaemon`` as a script (``frozen_daemon.py serve
--socket ...``). The daemon's forkserver also imports this module as a
preload (``ALPHA_ENGINE_DAEMON_PRELOAD=golden.frozen_daemon``), so every
forked heavy call inherits the same frozen clock and the figure spies, which
stream their captures to ``GOLDEN_CAPTURE_DIR`` for the harness to collect.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if sys.path and Path(sys.path[0] or ".").resolve() == _HERE:
    sys.path.pop(0)                      # never shadow top-level modules
_TESTS = str(_HERE.parent)
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)

import time_machine  # noqa: E402

from golden import harness  # noqa: E402

harness.prepare_process()
_TRAVEL = time_machine.travel(harness.frozen_instant(), tick=False)
_TRAVEL.start()
harness.install_spies(sink=os.environ.get("GOLDEN_CAPTURE_DIR") or None)


if __name__ == "__main__":
    from alpha_engine.daemon import main

    sys.exit(main(sys.argv[1:]))
