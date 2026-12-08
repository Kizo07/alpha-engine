"""Golden parity: every recorded case re-run on the current code (uv env).

Selected only with ``-m golden`` (otherwise skipped):

    .venv/bin/python -m pytest tests/test_golden_parity.py -m golden -q

Compares against ``tests/golden/corpus/uv`` with ``tests/golden/tolerances.yaml``
and the intended-diff register ``tests/golden/INTENDED_DIFFS.yaml``. See
``tests/golden/harness.py`` for the normaliser and comparison rules.
"""
from __future__ import annotations

import pytest

from golden import cases, harness

pytestmark = pytest.mark.golden

REFERENCE_ENV = "uv"


@pytest.fixture(scope="module")
def golden_ws(request):
    expr = request.config.getoption("markexpr") or ""
    if "golden" not in expr:
        pytest.skip("golden suite runs only when selected with -m golden")
    if not harness.golden_snapshot_ready():
        pytest.skip("data_golden/ has no frozen snapshot (cp -a --reflink=always "
                    "data data_golden; ALPHA_ENGINE_DATA_DIR=data_golden "
                    ".venv/bin/alpha-engine build --skip-ingest)")
    ws = harness.Workspace("pytest")
    yield ws
    ws.close()


@pytest.fixture(scope="module")
def rules():
    return harness.Rules()


@pytest.mark.parametrize("case", cases.ALL_CASES, ids=lambda c: c.id)
def test_golden_parity(case, golden_ws, rules):
    expected = harness.load_record(REFERENCE_ENV, case.id)
    assert expected is not None, (
        f"{case.id} not recorded; run tests/golden/record.py --only '{case.id}'")
    actual = harness.run_case(case, golden_ws)
    diffs = harness.compare_records(expected, actual, rules)
    bad = harness.failing(diffs)
    assert not bad, f"{len(bad)} golden diff(s) in {case.id}:\n" + "\n".join(
        d.short() for d in bad[:20])
