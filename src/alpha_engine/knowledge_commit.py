"""Experiment-bundle builder for the Research Knowledge Plane (Phase 1).

Wraps backtest / factor / attribution outputs into first-class experiment
bundles matching the KB ``experiment`` schema::

    {hypothesis, methodology, parameters, metrics, datasets, code,
     environment, outcome, result_artifacts, family/execution hashes}

plus the two content signatures from the KB hashing spec, computed with
:mod:`alpha_engine.kb_hashing` (a byte-identical port of the server's
``deerflow.knowledge.hashing`` — the reference implementation):

- ``experiment_family_hash`` covers the ``design`` mapping
  (``{"hypothesis": <case-sensitive normalized text>, "methodology": <full
  methodology as submitted>}``). The server rebuilds this exact mapping in
  ``experiment_begin``, so client and server agree by construction. The
  bundle carries ``design`` explicitly for auditability.
- ``execution_hash`` covers the ``{design, code, data, parameters,
  environment}`` envelope with ``data = {"datasets": <refs as submitted>}``.
  NOTE: the HTTP commit client resolves short refs (``key@hash:vintage``)
  into dataset-version links before submitting; it MUST recompute the
  execution hash over the resolved links (family hash is unaffected —
  datasets are not in the design).

Interop authority: the server always recomputes and stores its own hashes
at commit time; bundle hashes are client-side pre-check hints (and the
server raises on mismatch when the client echoes them back). Cross-side
parity is pinned by ``tests/hash_vectors.json``, generated from the server.

This module builds bundles offline (no network); the HTTP commit client
is pending. All outputs are JSON-serializable.

Projection (v2 P3): every op answer carries its provenance record in
``_meta.alpha_engine.provenance`` (op, params, snapshot_id + its data end,
code / config hashes, env, computed_at; ``telemetry.provenance``). Given
that record, ``bundle_from_*`` / ``bundle_from_op`` are a pure projection
of provenance + result: parameters, code, environment (incl. the data
snapshot) and ``completed_at`` come from the record -- nothing is
re-derived (no git / pip subprocess, no clock read). Without a record the
historical capture (``code_pointer`` / ``environment_pointer``) is used.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from .dataset_manifest import canonical_json, utcnow_iso
from .kb_hashing import build_design, execution_hash as _execution_hash
from .kb_hashing import experiment_family_hash as _family_hash
from .kb_hashing import make_idempotency_key

BUNDLE_SCHEMA = "alpha_engine.experiment_bundle/2"
"""Schema tag stamped on every experiment bundle produced here."""

#: Methodology fields required for a machine-checkable bundle. ``pit`` must
#: be a dict carrying at least ``point_in_time`` (bool).
REQUIRED_METHODOLOGY = ("universe", "frequency", "horizon",
                        "transaction_cost_model", "pit")

OUTCOMES = frozenset({"success", "failure", "inconclusive"})
FAILURE_CLASSES = frozenset(
    {"data", "code", "statistical", "execution", "hypothesis"})
STATUSES = frozenset(
    {"planned", "running", "completed", "failed", "invalidated"})


# ---------------------------------------------------------------------------
# hashes (delegating to kb_hashing — the server-spec port)
# ---------------------------------------------------------------------------

def experiment_family_hash(hypothesis: str, methodology: dict) -> str:
    """Hash identifying conceptually equivalent research designs.

    Covers ``design = {"hypothesis", "methodology"}`` exactly as the
    server's ``experiment_begin`` rebuilds it (case-sensitive hypothesis,
    full methodology mapping, domain-separated). Raises ``ValueError`` on
    an empty hypothesis.
    """
    return _family_hash(build_design(hypothesis, methodology or {}))


def execution_hash(*, hypothesis: str, methodology: dict,
                   parameters: dict | None = None,
                   datasets: list | None = None,
                   code: dict | None = None,
                   environment: dict | None = None) -> str:
    """Hash identifying one exact computation (rerun detector).

    Covers the ``{design, code, data, parameters, environment}`` envelope
    with ``data = {"datasets": datasets}``, mirroring the server. The
    ``datasets`` list holds whatever refs/links are submitted (short
    ``key@hash:vintage`` refs here; the HTTP commit client resolves them
    to version links and recomputes over the resolved list).
    """
    design = build_design(hypothesis, methodology or {})
    return _execution_hash(design=design, code=code or {},
                           data={"datasets": list(datasets or [])},
                           parameters=parameters or {},
                           environment=environment or {})


def idempotency_key(run_id: str, sequence: int, payload: Any) -> str:
    """KB write key (server-identical ``make_idempotency_key``)."""
    return make_idempotency_key(run_id, sequence, payload)


def result_artifact_ref(name: str, payload: Any,
                        media_type: str = "application/json") -> dict:
    """Content-addressed result ref (``artifact://sha256/<digest>``).

    The digest covers the canonical JSON bytes of ``payload``; ``storage_uri``
    is left ``None`` (the object store assigns it at commit time).
    """
    blob = canonical_json(payload).encode("utf-8")
    digest = hashlib.sha256(blob).hexdigest()
    return {"name": str(name), "sha256": digest,
            "uri": f"artifact://sha256/{digest}",
            "media_type": media_type, "byte_size": len(blob),
            "storage_uri": None}


# ---------------------------------------------------------------------------
# code / environment capture (best-effort, never raises)
# ---------------------------------------------------------------------------

def _git(root: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def code_pointer(root: str | Path | None = None) -> dict:
    """Code provenance: git commit SHA + dirty flag when available.

    ``root`` defaults to the alpha_engine repo root. Outside a git checkout
    (or when git is missing) the hash fields are ``None`` with
    ``method: "unavailable"``; never raises.
    """
    repo = Path(root) if root else Path(__file__).resolve().parents[2]
    commit = _git(repo, "rev-parse", "HEAD")
    if commit is None:
        return {"git_commit": None, "dirty": None, "method": "unavailable",
                "root": str(repo)}
    status = _git(repo, "status", "--porcelain")
    return {"git_commit": commit,
            "dirty": bool(status) if status is not None else None,
            "method": "git", "root": str(repo)}


def environment_pointer() -> dict:
    """Environment provenance: interpreter + dependency-lock hash.

    Prefers ``pip freeze`` output hashed to ``lock_hash`` (package names are
    *not* stored, only the hash + count); falls back to the interpreter
    version alone. Never raises.
    """
    out: dict[str, Any] = {
        "python": sys.version.split()[0],
        "lock_hash": None, "packages": None, "method": "unavailable",
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "freeze", "--exclude-editable"],
            capture_output=True, text=True, timeout=60)
        if proc.returncode == 0 and proc.stdout.strip():
            lines = sorted(l.strip() for l in proc.stdout.splitlines()
                           if l.strip() and "==" in l)
            blob = "\n".join(lines)
            out["lock_hash"] = hashlib.sha256(
                blob.encode("utf-8")).hexdigest()
            out["packages"] = len(lines)
            out["method"] = "pip-freeze"
    except (OSError, subprocess.SubprocessError):
        pass
    return out


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

def _check_methodology(methodology: Any) -> list[str]:
    problems: list[str] = []
    if not isinstance(methodology, dict):
        return ["methodology must be a dict"]
    for field in REQUIRED_METHODOLOGY:
        if field not in methodology:
            problems.append(f"methodology missing required field '{field}'")
    pit = methodology.get("pit")
    if "pit" in methodology:
        if not isinstance(pit, dict):
            problems.append("methodology.pit must be a dict")
        elif "point_in_time" not in pit:
            problems.append("methodology.pit must carry 'point_in_time'")
        elif not isinstance(pit["point_in_time"], bool):
            problems.append("methodology.pit.point_in_time must be a bool")
    for field in ("universe", "frequency", "horizon"):
        value = methodology.get(field)
        if field in methodology and not str(value or "").strip():
            problems.append(f"methodology.{field} must be non-empty")
    return problems


def validate_bundle(bundle: dict) -> list[str]:
    """Return a list of problems with ``bundle`` ([] = valid)."""
    problems: list[str] = []
    if not isinstance(bundle, dict):
        return ["bundle must be a dict"]
    for field in ("schema", "hypothesis", "design", "methodology",
                  "parameters", "experiment_family_hash", "execution_hash"):
        if field not in bundle:
            problems.append(f"missing required field '{field}'")
    if "hypothesis" in bundle and not str(bundle["hypothesis"] or "").strip():
        problems.append("hypothesis must be a non-empty string")
    if "design" in bundle and "methodology" in bundle \
            and "hypothesis" in bundle:
        try:
            expected = build_design(str(bundle["hypothesis"]),
                                    bundle["methodology"])
        except (TypeError, ValueError) as e:
            problems.append(f"design is not buildable: {e}")
        else:
            if bundle["design"] != expected:
                problems.append(
                    "design does not match hypothesis/methodology")
    if "methodology" in bundle:
        problems.extend(_check_methodology(bundle["methodology"]))
    for key in ("experiment_family_hash", "execution_hash"):
        value = bundle.get(key)
        if value is not None and (
                not isinstance(value, str) or len(value) != 64):
            problems.append(f"{key} must be a 64-char hex string")
    if bundle.get("outcome") is not None \
            and bundle["outcome"] not in OUTCOMES:
        problems.append(f"outcome must be one of {sorted(OUTCOMES)}")
    if bundle.get("failure_class") is not None \
            and bundle["failure_class"] not in FAILURE_CLASSES:
        problems.append(
            f"failure_class must be one of {sorted(FAILURE_CLASSES)}")
    if bundle.get("status") is not None and bundle["status"] not in STATUSES:
        problems.append(f"status must be one of {sorted(STATUSES)}")
    try:
        json.dumps(bundle)
    except TypeError as e:
        problems.append(f"bundle is not JSON-serializable: {e}")
    return problems


# ---------------------------------------------------------------------------
# bundle builder
# ---------------------------------------------------------------------------

def build_experiment_bundle(
    *,
    hypothesis: str,
    methodology: dict,
    parameters: dict | None = None,
    metrics: dict | None = None,
    dataset_manifests: list[dict] | None = None,
    dataset_refs: list[str] | None = None,
    code: dict | None = None,
    environment: dict | None = None,
    outcome: str | None = None,
    failure_class: str | None = None,
    result_payloads: dict[str, Any] | None = None,
    assumptions: list[dict] | None = None,
    project_id: str | None = None,
    run_id: str | None = None,
    sequence: int = 0,
    parent_experiment_id: str | None = None,
    replicated_experiment_id: str | None = None,
    status: str = "completed",
    started_at: str | None = None,
    completed_at: str | None = None,
) -> dict:
    """Assemble a validated experiment bundle.

    ``dataset_manifests`` (full manifest dicts from
    :mod:`alpha_engine.dataset_manifest`) and/or ``dataset_refs`` (short
    ``key@hash:vintage`` strings) both feed the ``datasets`` list and the
    execution hash. ``code``/``environment`` default to fresh
    :func:`code_pointer` / :func:`environment_pointer` captures.
    ``result_payloads`` maps artifact names to payloads and becomes
    content-addressed ``result_artifacts`` refs.

    Raises ``ValueError`` with every problem listed when validation fails.
    """
    from .dataset_manifest import _to_jsonable, manifest_ref  # noqa: PLC0415

    methodology = _to_jsonable(dict(methodology or {}))
    parameters = _to_jsonable(dict(parameters or {}))
    metrics = _to_jsonable(dict(metrics or {}))
    code = _to_jsonable(dict(code if code is not None
                             else code_pointer()))
    environment = _to_jsonable(dict(environment if environment is not None
                                    else environment_pointer()))
    assumptions = _to_jsonable(list(assumptions or []))

    refs: list[str] = list(dataset_refs or [])
    for manifest in dataset_manifests or []:
        refs.append(manifest_ref(manifest))
    refs = sorted(set(refs))

    design = build_design(str(hypothesis), methodology)
    family = experiment_family_hash(str(hypothesis), methodology)
    execution = execution_hash(hypothesis=str(hypothesis),
                               methodology=methodology, parameters=parameters,
                               datasets=refs, code=code,
                               environment=environment)

    artifacts = [result_artifact_ref(name, _to_jsonable(payload))
                 for name, payload in (result_payloads or {}).items()]

    bundle: dict[str, Any] = {
        "schema": BUNDLE_SCHEMA,
        "hypothesis": str(hypothesis),
        "design": design,
        "methodology": methodology,
        "parameters": parameters,
        "metrics": metrics,
        "datasets": refs,
        "code": code,
        "environment": environment,
        "outcome": outcome,
        "failure_class": failure_class,
        "status": status,
        "result_artifacts": artifacts,
        "assumptions": assumptions,
        "experiment_family_hash": family,
        "execution_hash": execution,
        "project_id": project_id,
        "created_by_run_id": run_id,
        "parent_experiment_id": parent_experiment_id,
        "replicated_experiment_id": replicated_experiment_id,
        "started_at": started_at,
        "completed_at": completed_at or utcnow_iso(),
    }
    if run_id is not None:
        bundle["idempotency_key"] = idempotency_key(
            run_id, sequence,
            {"execution_hash": execution,
             "metrics": metrics, "datasets": refs})

    problems = validate_bundle(bundle)
    if problems:
        raise ValueError("invalid experiment bundle:\n  "
                         + "\n  ".join(problems))
    return bundle


def bundle_to_json(bundle: dict) -> str:
    """Pretty JSON string form of a bundle (for transport/storage)."""
    return json.dumps(bundle, indent=2, sort_keys=True)


def bundle_from_json(text: str) -> dict:
    """Parse ``bundle_to_json`` output back into a bundle dict."""
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("bundle JSON must decode to an object.")
    return obj


# ---------------------------------------------------------------------------
# engine-output wrappers (tolerant: unknown keys ride along, never crash)
# ---------------------------------------------------------------------------

def _scalar_metrics(result: dict, keep: set[str] | None = None) -> dict:
    out: dict[str, Any] = {}
    for key, value in (result or {}).items():
        if keep is not None and key not in keep:
            continue
        if value is None or isinstance(value, (bool, int, float, str)):
            out[key] = value
    return out


def _fill_sample_period(methodology: dict, window: Any) -> dict:
    method = dict(methodology)
    if method.get("sample_period") is None and isinstance(window, dict):
        start, end = window.get("start"), window.get("end")
        if start and end:
            method["sample_period"] = {"start": str(start), "end": str(end)}
    return method


def bundle_from_backtest(result: dict, *, hypothesis: str,
                         methodology: dict,
                         parameters: dict | None = None,
                         provenance: Any = None,
                         **kwargs: Any) -> dict:
    """Wrap a ``spark_bridge.run_backtest``-style result into a bundle.

    ``result["params"]`` seeds the parameters (explicit ``parameters`` win
    on conflict); ``result["window"]`` fills ``methodology.sample_period``
    and ``result["universe_as_of"]`` fills ``methodology.pit.universe_as_of``
    when the caller did not set them. The full result is kept as the
    ``backtest_result`` artifact.
    """
    result = dict(result or {})
    merged = {**_to_jsonable_scalar_dict(result.get("params")),  # type: ignore[arg-type]
              **_project(provenance, kwargs, dict(parameters or {}))}
    method = _fill_sample_period(methodology, result.get("window"))
    pit = dict(method.get("pit") or {})
    if pit.get("universe_as_of") is None and result.get("universe_as_of"):
        pit["universe_as_of"] = result["universe_as_of"]
    method["pit"] = pit
    keep = {"sr", "T", "skew", "kurt", "gross_sr", "cost_drag", "ic_mean",
            "oos_sr", "oos_T", "symbols", "daily_cost"}
    metrics = dict(kwargs.pop("metrics", None) or _scalar_metrics(result, keep))
    payloads = {"backtest_result": result, **(kwargs.pop("result_payloads", None) or {})}
    return build_experiment_bundle(
        hypothesis=hypothesis, methodology=method, parameters=merged,
        metrics=metrics, result_payloads=payloads, **kwargs)


def provenance_record(meta_or_record: Any) -> dict | None:
    """The provenance record from an MCP result ``_meta`` (or the record
    itself); None when absent."""
    if not isinstance(meta_or_record, dict):
        return None
    ae = meta_or_record.get("alpha_engine")
    if isinstance(ae, dict) and isinstance(ae.get("provenance"), dict):
        return ae["provenance"]
    if isinstance(meta_or_record.get("provenance"), dict):
        return meta_or_record["provenance"]
    if "op" in meta_or_record and "params_hash" in meta_or_record:
        return meta_or_record
    return None


def _project(provenance: Any, kwargs: dict, parameters: dict) -> dict:
    """Pure projection of a provenance record into bundle kwargs:
    parameters <- record params (explicit ones win), code <- code/config
    hashes, environment <- env + data snapshot, completed_at <- record.
    Explicit code/environment/completed_at kwargs still win."""
    rec = provenance_record(provenance)
    if rec is None:
        return parameters
    merged = {**_to_jsonable_scalar_dict(rec.get("params")), **parameters}
    kwargs.setdefault("code", {"code_hash": rec.get("code_hash"),
                               "config_hash": rec.get("config_hash"),
                               "op": rec.get("op"),
                               "method": "provenance"})
    kwargs.setdefault("environment", {
        **_to_jsonable_scalar_dict(rec.get("env")),
        "data_snapshot": {"snapshot_id": rec.get("snapshot_id"),
                          "as_of": rec.get("as_of")},
        "method": "provenance"})
    if kwargs.get("completed_at") is None:
        kwargs["completed_at"] = rec.get("computed_at")
    return merged


def bundle_from_op(result: dict, provenance: Any, *, hypothesis: str,
                   methodology: dict, **kwargs: Any) -> dict:
    """Bundle for any op answer, projected from its provenance record
    (``_meta`` of the MCP result, or the record): dispatches on the op
    (backtests, factor analysis, attribution; other ops keep their
    top-level scalars as metrics and the answer as ``op_result``)."""
    rec = provenance_record(provenance)
    if rec is None:
        raise ValueError("bundle_from_op needs a provenance record "
                         "(_meta.alpha_engine.provenance)")
    name = str(rec.get("op") or "")
    if name in ("run_backtest", "run_momentum_backtest"):
        return bundle_from_backtest(result, hypothesis=hypothesis,
                                    methodology=methodology,
                                    provenance=rec, **kwargs)
    if name == "run_factor_analysis":
        params = rec.get("params") or {}
        return bundle_from_factor(
            result, hypothesis=hypothesis, methodology=methodology,
            signal=params.get("expression") or params.get("signal_name"),
            provenance=rec, **kwargs)
    if name == "attribute_portfolio":
        return bundle_from_attribution(result, hypothesis=hypothesis,
                                       methodology=methodology,
                                       provenance=rec, **kwargs)
    result = dict(result or {})
    parameters = _project(rec, kwargs, dict(kwargs.pop("parameters", None)
                                            or {}))
    metrics = dict(kwargs.pop("metrics", None) or _scalar_metrics(result))
    payloads = {"op_result": result,
                **(kwargs.pop("result_payloads", None) or {})}
    return build_experiment_bundle(
        hypothesis=hypothesis,
        methodology=_fill_sample_period(methodology, result.get("window")),
        parameters=parameters, metrics=metrics, result_payloads=payloads,
        **kwargs)


def _to_jsonable_scalar_dict(value: Any) -> dict:
    if not isinstance(value, dict):
        return {}
    return {str(k): v for k, v in value.items()}


def bundle_from_factor(result: dict, *, hypothesis: str,
                       methodology: dict,
                       parameters: dict | None = None,
                       signal: str | None = None,
                       provenance: Any = None,
                       **kwargs: Any) -> dict:
    """Wrap a factor-analysis result (``run_analysis``-style) into a bundle.

    Top-level scalar entries become metrics when the caller passes none;
    ``signal`` (expression or builtin name) is recorded in the parameters
    when given. The full result is kept as the ``factor_result`` artifact.
    """
    result = dict(result or {})
    merged = _project(provenance, kwargs, dict(parameters or {}))
    if signal is not None and "signal" not in merged:
        merged["signal"] = signal
    method = _fill_sample_period(methodology, result.get("window"))
    metrics = dict(kwargs.pop("metrics", None) or _scalar_metrics(result))
    payloads = {"factor_result": result, **(kwargs.pop("result_payloads", None) or {})}
    return build_experiment_bundle(
        hypothesis=hypothesis, methodology=method, parameters=merged,
        metrics=metrics, result_payloads=payloads, **kwargs)


def bundle_from_attribution(result: dict, *, hypothesis: str,
                            methodology: dict,
                            parameters: dict | None = None,
                            provenance: Any = None,
                            **kwargs: Any) -> dict:
    """Wrap an ``attribution.factor_attribution``-style result into a bundle.

    Extracts ``alpha_annualized``/``r2``/``residual_vol_annualized``/``n_obs``
    plus per-factor betas as ``metrics["factor_betas"]`` when the caller
    passes no metrics. The full result is kept as the
    ``attribution_result`` artifact.
    """
    result = dict(result or {})
    parameters = _project(provenance, kwargs, dict(parameters or {}))
    if kwargs.get("metrics") is None:
        metrics = _scalar_metrics(
            result, {"alpha_annualized", "alpha_tstat", "r2",
                     "residual_vol_annualized", "n_obs"})
        factors = result.get("factors")
        if isinstance(factors, dict):
            betas = {}
            for name, entry in factors.items():
                if isinstance(entry, dict) and "beta" in entry:
                    betas[str(name)] = entry["beta"]
            if betas:
                metrics["factor_betas"] = betas
        kwargs["metrics"] = metrics
    payloads = {"attribution_result": result,
                **(kwargs.pop("result_payloads", None) or {})}
    return build_experiment_bundle(
        hypothesis=hypothesis, methodology=methodology,
        parameters=parameters, result_payloads=payloads, **kwargs)
