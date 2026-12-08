"""Tests for kb_hashing: the server-spec port + cross-side parity.

``hash_vectors.json`` is byte-identical to
``deer-flow/backend/tests/hash_vectors.json`` (generated from the server
reference implementation). This suite asserting the same file is the
parity half of the interop contract: any drift in this port fails here.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_engine.kb_hashing import (  # noqa: E402
    EXECUTION_DOMAIN,
    FAMILY_DOMAIN,
    IDEMPOTENCY_DOMAIN,
    build_design,
    canonical_json,
    execution_hash,
    experiment_family_hash,
    make_idempotency_key,
    normalize,
    normalize_text,
)

FUNCS = {
    "canonical_json": canonical_json,
    "execution_hash": execution_hash,
    "experiment_family_hash": experiment_family_hash,
    "make_idempotency_key": make_idempotency_key,
}


def _load_vectors():
    doc = json.loads(
        (Path(__file__).parent / "hash_vectors.json").read_text())
    assert doc["vectors"], "no vectors in hash_vectors.json"
    return doc["vectors"]


def test_all_hash_vectors_match_server_reference():
    for item in _load_vectors():
        func = FUNCS[item["func"]]
        assert func(**item["args"]) == item["expected"], item["name"]


def test_nfc_pair_agrees_and_case_pair_differs():
    by_name = {v["name"]: v["expected"] for v in _load_vectors()}
    assert by_name["family_nfc_composed"] == by_name["family_nfc_decomposed"]
    assert by_name["family_case_differs"] != by_name["family_basic"]
    assert by_name["family_whitespace_collapsed"] == by_name["family_basic"]
    assert by_name["family_bool_vs_int"] != by_name["family_int_one"]


def test_domains_match_server_spec():
    assert FAMILY_DOMAIN == "quantflow.experiment_family/v1"
    assert EXECUTION_DOMAIN == "quantflow.execution/v1"
    assert IDEMPOTENCY_DOMAIN == "quantflow.idempotency/v1"


def test_normalize_rejects_non_json_native():
    with pytest.raises(TypeError):
        normalize(b"bytes")
    with pytest.raises(TypeError):
        normalize({1, 2})
    with pytest.raises(TypeError):
        normalize({1: "non-string key"})
    with pytest.raises(ValueError):
        normalize(float("nan"))
    assert normalize(-0.0) == 0.0
    assert normalize((1, 2)) == [1, 2]


def test_normalize_text_is_case_sensitive():
    assert normalize_text("  AAPL  momentum\n") == "AAPL momentum"
    assert normalize_text("aapl momentum") != normalize_text("AAPL momentum")
    with pytest.raises(TypeError):
        normalize_text(123)


def test_build_design_validates():
    design = build_design(" H ", {"a": 1})
    assert design == {"hypothesis": "H", "methodology": {"a": 1}}
    with pytest.raises(ValueError):
        build_design("   ", {})
    with pytest.raises(TypeError):
        build_design("H", ["not-a-mapping"])


def test_execution_hash_envelope_shape():
    design = build_design("H", {"m": 1})
    h = execution_hash(design=design, code={"c": 1}, data={"datasets": []},
                       parameters={"p": 1}, environment={"e": 1})
    assert len(h) == 64
    with pytest.raises(TypeError):
        execution_hash(design=[], code={}, data={}, parameters={},
                       environment={})
