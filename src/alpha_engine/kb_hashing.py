"""Canonical hashing for experiments — client-side port of the server spec.

This module MUST stay byte-identical in behavior to
``deerflow.knowledge.hashing`` (the reference implementation). The domain
strings, normalization rules, canonical JSON form, and envelope shapes are
copied verbatim from the server; any intentional divergence is a protocol
break and must bump ``BUNDLE_SCHEMA`` in :mod:`alpha_engine.knowledge_commit`.

Cross-implementation parity is pinned by ``tests/hash_vectors.json``
(generated from the server implementation — see the deer-flow backend test
``test_knowledge_hash_vectors.py`` for the generator). Both suites assert the
same vectors, so a silent drift on either side fails loudly.

Deliberate differences from the first client draft (``BUNDLE_SCHEMA`` v1):

* Hypothesis comparison is **case-sensitive** (whitespace-collapsed,
  NFC-normalized). ``"AAPL"`` and ``"aapl"`` are different designs.
* The family hash covers the **full methodology mapping as submitted** —
  no field subsetting, no cost-kind views. Whatever methodology the bundle
  carries is exactly what the server hashes, so client and server agree by
  construction.
* Every digest is domain-separated (``"<domain>\\x00"`` prefix), so family,
  execution, and idempotency digests can never collide across domains.

Inputs must already be JSON-native (use ``dataset_manifest._to_jsonable``
first); like the server, this module rejects bytes/sets/objects and
non-finite floats rather than guessing a conversion.
"""
from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections.abc import Mapping
from typing import Any

FAMILY_DOMAIN = "quantflow.experiment_family/v1"
EXECUTION_DOMAIN = "quantflow.execution/v1"
IDEMPOTENCY_DOMAIN = "quantflow.idempotency/v1"

__all__ = [
    "FAMILY_DOMAIN",
    "EXECUTION_DOMAIN",
    "IDEMPOTENCY_DOMAIN",
    "normalize",
    "normalize_text",
    "canonical_json",
    "canonical_bytes",
    "sha256_hex",
    "build_design",
    "experiment_family_hash",
    "execution_hash",
    "make_idempotency_key",
]


def normalize(value: Any) -> Any:
    """Normalize a value to a canonical JSON-native structure.

    Mirrors ``deerflow.knowledge.hashing.normalize`` exactly: NFC strings,
    tuples become lists, ``-0.0`` becomes ``0.0``; bytes/sets/objects and
    non-string mapping keys raise ``TypeError``; non-finite floats raise
    ``ValueError``.
    """
    if value is None or isinstance(value, (bool, int, str)):
        if isinstance(value, str):
            return unicodedata.normalize("NFC", value)
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                f"Cannot canonicalize non-finite float: {value!r}")
        if value == 0.0:
            return 0.0
        return value
    if isinstance(value, (list, tuple)):
        return [normalize(item) for item in value]
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    "Cannot canonicalize mapping with non-string key: "
                    f"{key!r}")
            normalized[unicodedata.normalize("NFC", key)] = normalize(item)
        return normalized
    raise TypeError(
        f"Cannot canonicalize value of type {type(value).__name__}: "
        f"{value!r}")


def normalize_text(text: str) -> str:
    """Normalize free-text hypothesis input for identity purposes.

    Strips leading/trailing whitespace and collapses internal runs to
    single spaces (NFC). Case-sensitive by design.
    """
    if not isinstance(text, str):
        raise TypeError(
            f"normalize_text expects str, got {type(text).__name__}")
    return " ".join(unicodedata.normalize("NFC", text).split())


def canonical_json(value: Any) -> str:
    """Canonical JSON: sorted keys, compact separators, ASCII."""
    return json.dumps(normalize(value), sort_keys=True,
                      separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)


def canonical_bytes(value: Any) -> bytes:
    """UTF-8 bytes of the canonical JSON serialization."""
    return canonical_json(value).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    """Lowercase hex SHA-256 digest of raw bytes."""
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError(f"sha256_hex expects bytes, got {type(data).__name__}")
    return hashlib.sha256(bytes(data)).hexdigest()


def _domain_hash(domain: str, payload: Any) -> str:
    return sha256_hex(domain.encode("utf-8") + b"\x00"
                      + canonical_bytes(payload))


def _require_design(design: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(design, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(design).__name__}")
    return design


def build_design(hypothesis: str, methodology: Mapping[str, Any]) -> dict:
    """Build the family-level design mapping the server will hash.

    ``{"hypothesis": normalize_text(hypothesis), "methodology": dict}`` —
    the full methodology as submitted, no subsetting. The server's
    ``experiment_begin`` rebuilds this exact mapping from the bundle's
    hypothesis/methodology, so client and server family hashes agree.
    """
    if not isinstance(hypothesis, str) or not hypothesis.strip():
        raise ValueError("hypothesis must be a non-empty string.")
    _require_design(methodology, "methodology")
    return {"hypothesis": normalize_text(hypothesis),
            "methodology": dict(methodology)}


def experiment_family_hash(design: Mapping[str, Any]) -> str:
    """Family hash over a design mapping (see :func:`build_design`)."""
    _require_design(design, "design")
    return _domain_hash(FAMILY_DOMAIN, design)


def execution_hash(
    *,
    design: Mapping[str, Any],
    code: Mapping[str, Any],
    data: Mapping[str, Any],
    parameters: Mapping[str, Any],
    environment: Mapping[str, Any],
) -> str:
    """Execution hash over the exact-computation envelope.

    Envelope ``{"design", "code", "data", "parameters", "environment"}``
    mirrors the server. ``data`` carries ``{"datasets": [...]}`` with the
    dataset refs/links exactly as submitted.
    """
    _require_design(design, "design")
    _require_design(code, "code")
    _require_design(data, "data")
    _require_design(parameters, "parameters")
    _require_design(environment, "environment")
    envelope = {
        "design": design,
        "code": code,
        "data": data,
        "parameters": parameters,
        "environment": environment,
    }
    return _domain_hash(EXECUTION_DOMAIN, envelope)


def make_idempotency_key(run_id: str, sequence: int, payload: Any) -> str:
    """Deterministic idempotency key (mirrors the server exactly)."""
    if not isinstance(run_id, str) or not run_id.strip():
        raise TypeError("run_id must be a non-empty string")
    if not isinstance(sequence, int) or isinstance(sequence, bool) \
            or sequence < 0:
        raise TypeError("sequence must be a non-negative int")
    prefix = run_id.encode("utf-8") + b"\x00" \
        + str(sequence).encode("ascii") + b"\x00"
    return sha256_hex(IDEMPOTENCY_DOMAIN.encode("utf-8") + b"\x00"
                      + prefix + canonical_bytes(payload))
