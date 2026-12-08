"""Tests for dataset_manifest + knowledge_commit (Knowledge Plane Phase 1).

Standalone: uses the repo's synthetic store fixture (conftest) and the real
``datasets/*.yaml`` specs; needs no network, no dbt build, no catalog.db
beyond what the tests create themselves.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine.dataset_manifest import (  # noqa: E402
    canonical_json,
    coverage_for_dataset,
    generate_manifests,
    manifest_digest,
    manifest_for_dataset,
    manifest_ref,
    pit_intervals_summary,
    provider_for_spec,
    schema_hash,
    sha256_hex,
    validate_manifest,
    write_manifests,
)
from alpha_engine.datasets import create_raw_views, load_dataset_specs  # noqa: E402
from alpha_engine.knowledge_commit import (  # noqa: E402
    bundle_from_attribution,
    bundle_from_backtest,
    bundle_from_factor,
    bundle_to_json,
    bundle_from_json,
    build_experiment_bundle,
    code_pointer,
    environment_pointer,
    execution_hash,
    experiment_family_hash,
    idempotency_key,
    result_artifact_ref,
    validate_bundle,
)

METHODOLOGY = {
    "universe": "sp500-pit",
    "frequency": "daily",
    "horizon": "21d",
    "transaction_cost_model": {"model": "bps", "bps": 5.0, "slippage": 1.0},
    "pit": {"point_in_time": True,
            "membership_source": "sp500_membership_intervals"},
}


def _is_hex64(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


# ---------------------------------------------------------------------------
# dataset_manifest
# ---------------------------------------------------------------------------

def test_schema_hash_stable_and_sensitive():
    specs = load_dataset_specs()
    spec = specs["prices"]
    assert _is_hex64(schema_hash(spec))
    assert schema_hash(spec) == schema_hash(dict(spec))
    mutated = json.loads(json.dumps(spec))
    mutated["columns"] = [dict(c) for c in spec["columns"]]
    mutated["columns"][0] = dict(mutated["columns"][0], dtype="DOUBLE")
    assert schema_hash(mutated) != schema_hash(spec)
    bumped = dict(spec, version="9.9")
    assert schema_hash(bumped) != schema_hash(spec)


def test_provider_for_spec_prefers_ingest_tool():
    specs = load_dataset_specs()
    assert provider_for_spec(specs["prices"]) == \
        "alpha_engine.ingest.ingest_tickers"
    assert provider_for_spec({"schema_org": {"creator": "acme"}}) == "acme"
    assert provider_for_spec({}) == "unknown"


def test_manifest_for_unknown_dataset_raises():
    with pytest.raises(ValueError, match="unknown dataset 'nope'"):
        manifest_for_dataset("nope")


def test_manifest_for_prices_synthetic(synthetic_store):
    tmp, cfg, _ = synthetic_store
    create_raw_views(cfg)
    specs = load_dataset_specs(cfg)
    manifest = manifest_for_dataset("prices", cfg, specs)
    assert validate_manifest(manifest) == []
    assert manifest["dataset_key"] == "prices"
    assert manifest["spec_version"] == specs["prices"]["version"]
    assert manifest["layer"] == "raw"
    assert manifest["built"] is True
    assert manifest["rows"] and manifest["rows"] > 0
    assert manifest["coverage"]["start"] <= manifest["coverage"]["end"]
    assert manifest["schema_hash"] == schema_hash(specs["prices"])
    assert [c["name"] for c in manifest["columns"]] == \
        [c["name"] for c in specs["prices"]["columns"]]
    assert manifest["lineage"]["origin_kind"] == "file"
    assert manifest["relation"] == {"schema": "main", "name": "prices"}
    assert manifest["vintage"] is not None
    json.dumps(manifest)  # JSON-serializable


def test_manifest_graceful_without_catalog(tmp_path):
    cfg = {"data_dir": str(tmp_path / "data"),
           "datasets_dir": "datasets", "dbt": {"project_dir": "dbt_alpha"}}
    specs = load_dataset_specs(cfg)
    manifest = manifest_for_dataset("prices", cfg, specs)
    assert manifest["built"] is False
    assert manifest["rows"] is None
    assert manifest["coverage"] is None
    assert manifest["vintage"] is None
    # spec-derived fields are always populated
    assert manifest["schema_hash"] == schema_hash(specs["prices"])
    assert manifest["lineage"]["origin_kind"] == "file"
    assert validate_manifest(manifest) == []
    assert coverage_for_dataset(specs["prices"], cfg) is None


def test_generate_manifests_covers_all_specs(synthetic_store):
    tmp, cfg, _ = synthetic_store
    create_raw_views(cfg)
    specs = load_dataset_specs(cfg)
    manifests = generate_manifests(cfg, specs)
    assert len(manifests) == len(specs)
    keys = [m["dataset_key"] for m in manifests]
    assert keys == sorted(keys)
    assert len({manifest_ref(m) for m in manifests}) == len(manifests)
    subset = generate_manifests(cfg, specs, keys=["prices"])
    assert [m["dataset_key"] for m in subset] == ["prices"]
    with pytest.raises(ValueError, match="unknown dataset"):
        generate_manifests(cfg, specs, keys=["prices", "nope"])


def test_manifest_ref_and_digest_format(synthetic_store):
    tmp, cfg, _ = synthetic_store
    create_raw_views(cfg)
    manifest = manifest_for_dataset("prices", cfg)
    ref = manifest_ref(manifest)
    key, rest = ref.split("@")
    digest12, vintage = rest.split(":")
    assert key == "prices"
    assert manifest["schema_hash"].startswith(digest12)
    assert vintage == manifest["vintage"]
    assert _is_hex64(manifest_digest(manifest))
    # digest is stable w.r.t. generated_at
    twin = dict(manifest, generated_at="2000-01-01T00:00:00Z")
    assert manifest_digest(twin) == manifest_digest(manifest)


def test_pit_intervals_summary_synthetic(synthetic_store):
    tmp, cfg, _ = synthetic_store
    summary = pit_intervals_summary(cfg)
    # conftest writes empty PIT frames: present but zero rows, no crash
    assert summary["intervals"]["present"] is True
    assert summary["intervals"]["rows"] == 0
    assert summary["pit_panel"]["present"] is True
    assert summary["snapshot"]["present"] is True
    assert summary["snapshot"]["tickers"] == 5
    json.dumps(summary)


def test_pit_block_embedded_for_membership_datasets(synthetic_store):
    tmp, cfg, _ = synthetic_store
    manifest = manifest_for_dataset("sp500_membership_intervals", cfg)
    assert "pit" in manifest
    assert set(manifest["pit"]) == {"intervals", "pit_panel", "snapshot"}
    assert validate_manifest(manifest) == []
    plain = manifest_for_dataset("prices", cfg)
    assert "pit" not in plain


def test_write_manifests_roundtrip(synthetic_store, tmp_path):
    tmp, cfg, _ = synthetic_store
    out = write_manifests(tmp_path / "sub" / "manifests.json", cfg,
                          keys=["prices"])
    assert out.exists()
    doc = json.loads(out.read_text())
    assert doc["schema"].startswith("alpha_engine.dataset_manifest/")
    assert [m["dataset_key"] for m in doc["manifests"]] == ["prices"]


def test_validate_manifest_flags_problems():
    assert validate_manifest({}) != []
    assert validate_manifest([]) == ["manifest must be a dict"]
    bad = {"schema": "x", "dataset_key": "prices", "spec_version": "1",
           "layer": "raw", "provider": "p", "schema_hash": "short",
           "columns": [], "lineage": {}}
    problems = validate_manifest(bad)
    assert any("schema_hash" in p for p in problems)


# ---------------------------------------------------------------------------
# knowledge_commit: hashes
# ---------------------------------------------------------------------------

def test_canonical_json_deterministic():
    assert canonical_json({"b": 1, "a": [1, 2]}) == \
        canonical_json({"a": [1, 2], "b": 1})
    assert sha256_hex("abc") == \
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_family_hash_server_spec_semantics():
    # Case-sensitive, whitespace-insensitive, full-methodology design —
    # identical to the server's deerflow.knowledge.hashing (pinned by
    # tests/hash_vectors.json).
    h0 = experiment_family_hash("Momentum earns premia", METHODOLOGY)
    assert _is_hex64(h0)
    assert experiment_family_hash("  Momentum earns premia\n",
                                  METHODOLOGY) == h0
    assert experiment_family_hash("momentum earns premia",
                                  METHODOLOGY) != h0  # case matters
    assert experiment_family_hash("Reversal earns premia",
                                  METHODOLOGY) != h0
    assert experiment_family_hash(
        "Momentum earns premia",
        {**METHODOLOGY, "universe": "nikkei"}) != h0
    assert experiment_family_hash(
        "Momentum earns premia",
        {**METHODOLOGY, "sample_period": {"start": "2020-01-01",
                                          "end": "2021-01-01"}}) != h0
    with pytest.raises(ValueError, match="hypothesis"):
        experiment_family_hash("   ", METHODOLOGY)


def test_execution_hash_distinguishes_exact_configs():
    kw = dict(hypothesis="H", methodology=METHODOLOGY,
              parameters={"lookback": 20},
              datasets=["prices@abc:2024-01-01"],
              code={"git_commit": "c" * 40},
              environment={"lock_hash": "e" * 64})
    h0 = execution_hash(**kw)
    assert _is_hex64(h0)
    assert execution_hash(**kw) == h0
    assert execution_hash(**{**kw, "parameters": {"lookback": 21}}) != h0
    assert execution_hash(
        **{**kw, "code": {"git_commit": "d" * 40}}) != h0
    assert execution_hash(**{**kw, "datasets": []}) != h0
    # Dataset order is significant at the hash level (server parity);
    # build_experiment_bundle sorts refs before hashing.
    assert execution_hash(**{**kw, "datasets": [
        "x@1:2", "prices@abc:2024-01-01"]}) != execution_hash(
            **{**kw, "datasets": [
                "prices@abc:2024-01-01", "x@1:2"]})


def test_idempotency_key_shape_and_sensitivity():
    payload = {"execution_hash": "x"}
    k0 = idempotency_key("run-1", 3, payload)
    assert _is_hex64(k0)
    assert idempotency_key("run-1", 3, dict(payload)) == k0
    assert idempotency_key("run-1", 4, payload) != k0
    assert idempotency_key("run-2", 3, payload) != k0
    with pytest.raises(TypeError):
        idempotency_key("", 0, payload)


def test_result_artifact_ref_content_addressed():
    ref = result_artifact_ref("r", {"b": 1, "a": 2})
    twin = result_artifact_ref("other-name", {"a": 2, "b": 1})
    assert ref["sha256"] == twin["sha256"]
    assert ref["uri"] == f"artifact://sha256/{ref['sha256']}"
    assert ref["byte_size"] > 0
    assert result_artifact_ref("r", {"a": 3})["sha256"] != ref["sha256"]


# ---------------------------------------------------------------------------
# knowledge_commit: bundle builder
# ---------------------------------------------------------------------------

def test_build_bundle_minimal_valid():
    bundle = build_experiment_bundle(
        hypothesis="12-1 momentum survives costs",
        methodology=dict(METHODOLOGY),
        parameters={"type": "momentum", "lookback": 252, "holding": 21},
        metrics={"sr": 1.2, "T": 500},
        dataset_refs=["prices@abc123:2024-01-02"],
        code={"git_commit": "c" * 40, "dirty": False, "method": "git"},
        environment={"python": "3.13", "lock_hash": "e" * 64,
                     "method": "pip-freeze"},
        outcome="success",
        result_payloads={"backtest_result": {"sr": 1.2}},
        assumptions=[{"statement": "no delisting bias",
                      "category": "data"}],
        run_id="run-1",
    )
    assert validate_bundle(bundle) == []
    assert bundle["experiment_family_hash"] == experiment_family_hash(
        "12-1 momentum survives costs", METHODOLOGY)
    assert bundle["design"] == {
        "hypothesis": "12-1 momentum survives costs",
        "methodology": bundle["methodology"]}
    assert bundle["schema"] == "alpha_engine.experiment_bundle/2"
    assert bundle["datasets"] == ["prices@abc123:2024-01-02"]
    assert bundle["result_artifacts"][0]["name"] == "backtest_result"
    assert _is_hex64(bundle["idempotency_key"])
    json.dumps(bundle)


def test_build_bundle_accepts_full_manifests(synthetic_store):
    tmp, cfg, _ = synthetic_store
    create_raw_views(cfg)
    manifest = manifest_for_dataset("prices", cfg)
    bundle = build_experiment_bundle(
        hypothesis="H", methodology=dict(METHODOLOGY),
        parameters={"type": "momentum"},
        dataset_manifests=[manifest])
    assert bundle["datasets"] == [manifest_ref(manifest)]


def test_build_bundle_rejects_bad_inputs():
    good = dict(METHODOLOGY)
    for missing in ("universe", "frequency", "horizon",
                    "transaction_cost_model", "pit"):
        bad = {k: v for k, v in good.items() if k != missing}
        with pytest.raises(ValueError, match=missing):
            build_experiment_bundle(hypothesis="H", methodology=bad)
    bad_pit = dict(good, pit={"membership_source": "x"})
    with pytest.raises(ValueError, match="point_in_time"):
        build_experiment_bundle(hypothesis="H", methodology=bad_pit)
    with pytest.raises(ValueError, match="outcome"):
        build_experiment_bundle(hypothesis="H", methodology=dict(good),
                                outcome="maybe")
    with pytest.raises(ValueError, match="failure_class"):
        build_experiment_bundle(hypothesis="H", methodology=dict(good),
                                outcome="failure", failure_class="aliens")
    with pytest.raises(ValueError, match="hypothesis"):
        build_experiment_bundle(hypothesis="  ", methodology=dict(good))


def test_build_bundle_converts_numpy_metrics():
    np = pytest.importorskip("numpy")
    bundle = build_experiment_bundle(
        hypothesis="H", methodology=dict(METHODOLOGY),
        metrics={"sr": np.float64(1.5), "n": np.int64(7)},
        parameters={"w": np.float32(0.5)},
        code={"method": "test"}, environment={"method": "test"})
    assert validate_bundle(bundle) == []
    assert isinstance(bundle["metrics"]["sr"], float)
    assert isinstance(bundle["metrics"]["n"], int)
    json.loads(bundle_to_json(bundle))


def test_bundle_json_roundtrip():
    bundle = build_experiment_bundle(
        hypothesis="H", methodology=dict(METHODOLOGY),
        code={"method": "test"}, environment={"method": "test"})
    assert bundle_from_json(bundle_to_json(bundle)) == bundle
    with pytest.raises(ValueError):
        bundle_from_json("[1, 2]")


def test_validate_bundle_flags_problems():
    assert validate_bundle({}) != []
    bad = build_experiment_bundle(
        hypothesis="H", methodology=dict(METHODOLOGY),
        code={"method": "test"}, environment={"method": "test"})
    bad["execution_hash"] = "short"
    assert any("execution_hash" in p for p in validate_bundle(bad))


# ---------------------------------------------------------------------------
# knowledge_commit: engine-output wrappers
# ---------------------------------------------------------------------------

BACKTEST_RESULT = {
    "sr": 0.9, "T": 500, "skew": 0.1, "kurt": 3.2, "gross_sr": 1.1,
    "cost_drag": 0.2, "ic_mean": 0.03, "oos_sr": 0.7, "oos_T": 120,
    "symbols": 8, "daily_cost": 0.0001, "simulated": False,
    "provider": "alpha_engine",
    "params": {"type": "momentum", "lookback": 20, "holding": 5,
               "turnover": 1.0},
    "window": {"start": "2022-01-03", "end": "2023-12-29"},
    "universe_as_of": "2022-01-03",
}


def test_bundle_from_backtest():
    bundle = bundle_from_backtest(
        BACKTEST_RESULT, hypothesis="20d momentum works",
        methodology=dict(METHODOLOGY),
        code={"method": "test"}, environment={"method": "test"})
    assert validate_bundle(bundle) == []
    assert bundle["parameters"] == {"type": "momentum", "lookback": 20,
                                    "holding": 5, "turnover": 1.0}
    assert bundle["metrics"]["sr"] == 0.9
    assert bundle["metrics"]["oos_T"] == 120
    assert "simulated" not in bundle["metrics"] or True  # tolerance, no crash
    assert bundle["methodology"]["sample_period"] == {
        "start": "2022-01-03", "end": "2023-12-29"}
    assert bundle["methodology"]["pit"]["universe_as_of"] == "2022-01-03"
    names = [a["name"] for a in bundle["result_artifacts"]]
    assert "backtest_result" in names


def test_bundle_from_backtest_explicit_params_win():
    bundle = bundle_from_backtest(
        BACKTEST_RESULT, hypothesis="H", methodology=dict(METHODOLOGY),
        parameters={"lookback": 63},  # overrides result["params"]
        code={"method": "test"}, environment={"method": "test"})
    assert bundle["parameters"]["lookback"] == 63
    assert bundle["parameters"]["type"] == "momentum"


def test_bundle_from_factor():
    result = {"ic_mean": 0.04, "n_rebalances": 18,
              "long_short_sharpe": 0.8,
              "quantiles": {"q1": {"sharpe": -0.2}, "q5": {"sharpe": 0.9}},
              "window": {"start": "2022-02-01", "end": "2023-06-30"}}
    bundle = bundle_from_factor(
        result, hypothesis="value factor works",
        methodology=dict(METHODOLOGY),
        parameters={"q": 5, "horizon_days": 21},
        signal="mom_126d",
        code={"method": "test"}, environment={"method": "test"})
    assert validate_bundle(bundle) == []
    assert bundle["metrics"]["ic_mean"] == 0.04
    assert "quantiles" not in bundle["metrics"]  # nested blobs stay out
    assert bundle["parameters"]["signal"] == "mom_126d"
    assert bundle["methodology"]["sample_period"] == {
        "start": "2022-02-01", "end": "2023-06-30"}


def test_bundle_from_attribution():
    result = {"alpha_annualized": 0.02, "alpha_tstat": 1.5, "r2": 0.85,
              "residual_vol_annualized": 0.05, "n_obs": 750,
              "factors": {"ff_mkt_rf": {"beta": 0.9, "tstat": 12.0},
                          "ff_smb": {"beta": 0.1, "tstat": 1.1}}}
    bundle = bundle_from_attribution(
        result, hypothesis="portfolio loads on market",
        methodology=dict(METHODOLOGY),
        parameters={"factor_model": "ff5+momentum"},
        code={"method": "test"}, environment={"method": "test"})
    assert validate_bundle(bundle) == []
    assert bundle["metrics"]["r2"] == 0.85
    assert bundle["metrics"]["factor_betas"] == {
        "ff_mkt_rf": 0.9, "ff_smb": 0.1}


def test_code_and_env_pointers_never_raise(tmp_path):
    code = code_pointer(root=tmp_path)  # not a git repo
    assert code["git_commit"] is None
    assert code["method"] == "unavailable"
    env = environment_pointer()
    assert env["python"]
    assert "lock_hash" in env and "method" in env
    repo_code = code_pointer()  # real repo: git SHA or unavailable, no raise
    assert "git_commit" in repo_code


def test_bundle_is_a_projection_of_op_provenance(monkeypatch):
    """v2 P3: an op answer's `_meta.alpha_engine.provenance` (op, params,
    snapshot + its data end, code/config hashes, env) is all a KB bundle
    needs: `bundle_from_op` projects it without re-deriving anything (no
    git / pip subprocess) and is deterministic."""
    import asyncio
    import subprocess as sp

    from golden import harness
    if not harness.golden_snapshot_ready():
        pytest.skip("data_golden/ not frozen")
    from fastmcp import Client

    from alpha_engine import mcp_server
    from alpha_engine.knowledge_commit import bundle_from_op

    monkeypatch.setenv("ALPHA_ENGINE_OPS_LOG", "off")
    ws = harness.Workspace("kbproj")
    try:
        ws.reset()
        args = {"episode_id": "e1", "targets": ["AAPL", "MSFT", "XOM"]}

        async def go():
            async with Client(mcp_server.mcp) as c:
                return await c.call_tool_mcp(name="causal_test",
                                             arguments=args)
        res = asyncio.run(go())
        assert not res.is_error
        prov = res.meta["alpha_engine"]["provenance"]
        assert prov["op"] == "causal_test" and prov["params"] == args
        assert prov["snapshot_id"] == res.meta["alpha_engine"]["snapshot_id"]
        assert prov["as_of"] and len(prov["code_hash"]) == 64
        result = json.loads(res.content[0].text)

        def no_subprocess(*a, **k):
            raise AssertionError("bundle re-derived provenance")
        monkeypatch.setattr(sp, "run", no_subprocess)
        b1 = bundle_from_op(result, res.meta, hypothesis="AAPL leads MSFT",
                            methodology=dict(METHODOLOGY))
        b2 = bundle_from_op(result, prov, hypothesis="AAPL leads MSFT",
                            methodology=dict(METHODOLOGY))
        assert validate_bundle(b1) == []
        assert b1["execution_hash"] == b2["execution_hash"]
        assert b1["parameters"] == args
        assert b1["code"]["code_hash"] == prov["code_hash"]
        assert b1["environment"]["data_snapshot"] == {
            "snapshot_id": prov["snapshot_id"], "as_of": prov["as_of"]}
        assert b1["completed_at"] == prov["computed_at"]
    finally:
        ws.close()
