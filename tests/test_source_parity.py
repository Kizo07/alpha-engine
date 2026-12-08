"""Source parity (v2 P4): every source spec, run through the fetch engine
on recorded vendor payloads (fake network, frozen clock), produces the
byte-identical data files the legacy fetchers produced from the same
payloads (``tests/fixtures/sources/<scenario>/expected``, recorded at
e445d44). The same run is then replayed from its landing zone with the
network cut off, which must reproduce the files again.

P5 intended changes: ``cftc``, ``finra_si``, ``pageviews``, ``edgar``,
``form4`` and ``thirteenf`` were empty live (vendor format / API
changes, see docs/SOURCES.md "P5 source fixes"); their scenarios follow
the live formats recorded 2026-11-17 and their ``expected/`` is the
fixed behaviour (re-recorded with ``_record.py`` at P5)."""
from __future__ import annotations

import json

import pandas as pd
import pytest

import source_harness as sh

SCENARIOS = sh.scenarios()


def _compare(sc: dict, root, label: str) -> None:
    exp_dir = sc["dir"] / "expected"
    expected = {str(p.relative_to(exp_dir)): p
                for p in exp_dir.rglob("*") if p.is_file()
                and p.name != "summary.json"}
    got = sh.changed_files(sc, root)
    assert sorted(got) == sorted(expected), label
    for rel, p in expected.items():
        if sh.sha(p) == sh.sha(got[rel]):
            continue
        if rel.endswith(".parquet"):   # show the first difference
            pd.testing.assert_frame_equal(pd.read_parquet(got[rel]),
                                          pd.read_parquet(p),
                                          check_exact=True)
        raise AssertionError(f"{label}: {rel} differs byte-wise")


@pytest.mark.parametrize("name", SCENARIOS)
def test_source_matches_legacy_output(name, tmp_path):
    sc = sh.load_scenario(name)
    summary = sh.run_scenario(sc, tmp_path / "data")
    want = json.loads((sc["dir"] / "expected" / "summary.json").read_text())
    strip = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}  # noqa: E731
    assert strip(summary) == strip(want)
    _compare(sc, tmp_path / "data", "live")

    try:
        from alpha_engine.fetch import landing
    except ImportError:   # pre-P4 tree: no landing zone to replay
        return
    if not landing.has_payloads(tmp_path / "data", sc):
        return
    replay = tmp_path / "replay"
    summary2 = sh.run_scenario(sc, replay, replay_from=tmp_path / "data")
    assert summary2["_requests"] == 0          # nothing reached the network
    assert strip(summary2) == strip(want)
    _compare(sc, replay, "replay")
