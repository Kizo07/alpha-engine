"""Integration: scripts/daily_refresh.sh writes the freshness contract on
every outcome (ok / failed / skipped / timeout) with per-step exits.

A stub ``alpha-engine`` stands in for the real CLI (no network, no
catalog); the real bash runner, lock and contract writer are exercised.
"""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "daily_refresh.sh"

STUB = """#!/usr/bin/env bash
# args: ext refresh --source X | factors refresh | build | status
step="$1"; [ "$1" = ext ] && step="$4"; [ "$1" = factors ] && step=factors_refresh
[ "$step" = "${STUB_SLEEP_STEP:-}" ] && sleep 30
[ "$step" = "${STUB_FAIL_STEP:-}" ] && exit 3
exit 0
"""

LSE = ["lse_stocks_daily", "lse_yields_daily", "lse_fundamentals",
       "lse_insider"]


def _run(tmp: Path, *args: str, **env: str) -> tuple[int, dict]:
    stub = tmp / "alpha-engine"
    stub.write_text(STUB)
    stub.chmod(0o755)
    e = dict(os.environ, AE=str(stub), AE_PY=sys.executable,
             AE_NO_FRESHNESS="1", AE_LOCK_FILE=str(tmp / "refresh.lock"),
             ALPHA_ENGINE_DATA_DIR=str(tmp / "data"),
             LSE_API_KEY="lse_live_test", **env)
    rc = subprocess.run(["bash", str(SCRIPT), *args], env=e,
                        capture_output=True, text=True, timeout=120).returncode
    status = tmp / "data" / "reports" / "status" / "latest_refresh.json"
    return rc, json.loads(status.read_text())


@pytest.mark.skipif(sys.platform != "linux", reason="flock/timeout")
def test_contract_written_on_every_outcome(tmp_path):
    # ok: all steps ran and exited 0
    rc, c = _run(tmp_path)
    assert rc == 0 and c["outcome"] == "ok" and c["overall_exit"] == 0
    assert list(c["steps"]) == [*LSE, "factors_refresh", "build"]
    assert set(c["steps"].values()) == {0}
    for k in ("generated_at", "freshness", "freshness_error", "job"):
        assert k in c

    # failed: factors fails, build still runs, exit = failing step's code
    rc, c = _run(tmp_path, STUB_FAIL_STEP="factors_refresh")
    assert rc == 3 and c["outcome"] == "failed"
    assert c["steps"]["factors_refresh"] == 3 and c["steps"]["build"] == 0

    # skipped: lock held elsewhere -> bounded wait, exit 75, steps null
    with open(tmp_path / "refresh.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        rc, c = _run(tmp_path, "--lock-wait", "1")
    assert rc == 75 and c["outcome"] == "skipped" and c["overall_exit"] == 75
    assert all(v is None for v in c["steps"].values())

    # timeout: job budget kills the hung step; later steps marked 124
    rc, c = _run(tmp_path, "--budget", "8",
                 STUB_SLEEP_STEP="lse_stocks_daily")
    assert rc == 124 and c["outcome"] == "timeout"
    assert c["steps"]["lse_stocks_daily"] == 124
    assert c["steps"]["build"] == 124

    hist = (tmp_path / "data" / "reports" / "status"
            / "refresh_history.jsonl").read_text().splitlines()
    assert [json.loads(h)["outcome"] for h in hist] == [
        "ok", "failed", "skipped", "timeout"]
