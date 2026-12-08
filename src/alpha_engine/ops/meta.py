"""``describe``: ontology + registry introspection for agents."""
from __future__ import annotations

import json

from ..core import ontology as onto
from ..core.ontology import Describe, DescribeRequest, ErrorKind, fail
from ..core.registry import OpContext, all_ops, op


def _op_entry(spec, detail: bool) -> dict:
    params = spec.params()
    if not detail:
        summary = spec.summary
        if len(summary) > 110:
            summary = summary[:107].rstrip() + "..."
        return {"name": spec.name, "summary": summary, "cost": spec.cost,
                "profiles": ",".join(sorted(spec.profiles)),
                "pit": spec.pit,
                "params": " ".join(p["name"] + ("*" if p["required"] else "")
                                   for p in params)}
    return {"name": spec.name, "description": spec.description,
            "cost": spec.cost, "profiles": sorted(spec.profiles),
            "pit": spec.pit, "cacheable": spec.cacheable,
            "artifacts": spec.artifacts, "aliases": list(spec.aliases),
            "timeout_s": spec.timeout_s, "domain": spec.domain,
            "params": params, "example": spec.example,
            "response": (spec.response.__name__ if spec.response is not None
                         else None)}


def _datasets(detail: bool, only: str = "") -> list[dict]:
    from ..datasets import load_dataset_specs
    from ..store import active_snapshot
    try:
        specs = load_dataset_specs()
    except Exception:  # noqa: BLE001 - describe never hard-fails
        specs = {}
    man: dict = {}
    try:
        snap = active_snapshot()
        if snap is not None:
            man = snap.manifest().get("datasets") or {}
    except Exception:  # noqa: BLE001
        man = {}
    out = []
    for name, spec in sorted(specs.items()):
        if only and name != only:
            continue
        cov = (man.get(name) or {}).get("coverage") or {}
        cols = spec.get("columns") or []
        origin = spec.get("origin") or {}
        relation = origin.get("view") or origin.get("model") or name
        if not detail:
            row = {"name": name, "layer": spec.get("layer"),
                   "cols": len(cols),
                   "coverage": (f"{cov.get('start')}..{cov.get('end')}"
                                if cov.get("start") or cov.get("end")
                                else None)}
            if relation != name:
                row["relation"] = relation
            out.append(row)
            continue
        out.append({
            "name": name, "layer": spec.get("layer"),
            "version": spec.get("version"), "relation": relation,
            "description": " ".join(str(spec.get("description", "")).split()),
            "columns": [{"name": c.get("name"), "dtype": c.get("dtype"),
                         "description": c.get("description")}
                        for c in cols],
            "coverage": cov,
            "schema_hash": (man.get(name) or {}).get("schema_hash"),
        })
    return out


@op("describe", request=DescribeRequest, response=Describe, cost="light",
    profiles={"research", "spark", "admin"}, example={"name": "sql"},
    brief="Index of this engine: ops (cost, profiles, PIT policy, params), "
          "datasets (relation, columns, coverage), error kinds, stamp "
          "vocabulary. detail=true or name=<op|dataset> for full schemas.")
def describe(req: DescribeRequest, ctx: OpContext) -> str:
    """Self-description of alpha_engine: every operation (summary, cost
    class light|heavy|write, profiles, PIT policy, parameters; `*` marks
    required), every dataset (SQL relation, column count, coverage of the
    pinned snapshot), the error kinds reported in
    `_meta.alpha_engine.error_kind`, and the provenance stamp vocabulary.
    Compact by default; detail=true adds descriptions, parameter types and
    defaults, examples, dataset columns and schema hashes. name=<op or
    dataset> returns only that entry in full."""
    name = req.name.strip()
    detail = bool(req.detail) or bool(name)
    ops = [s for s in all_ops() if not name or s.name == name
           or name in s.aliases]
    datasets = _datasets(detail, only="" if not name or ops else name)
    if name and not ops and not datasets:
        raise fail(ErrorKind.NOT_FOUND,
                   f"No op or dataset named {name!r}.")
    from ..store import active_snapshot_id
    out = {
        "snapshot_id": active_snapshot_id(),
        "ops": [_op_entry(s, detail) for s in ops],
        "datasets": datasets if (not name or not ops) else [],
        "error_kinds": [k.value for k in ErrorKind],
    }
    if detail and not name:
        out["stamps"] = dict(onto.STAMPS)
        out["universe_basis"] = list(onto.UniverseBasis.__args__)
        out["entities"] = {m.__name__: list(m.model_fields)
                           for m in onto.ENTITIES}
    elif not name:
        out["stamps"] = sorted(onto.STAMPS)
        out["universe_basis"] = list(onto.UniverseBasis.__args__)
    return json.dumps(out, default=str, indent=None if not detail else 1)
