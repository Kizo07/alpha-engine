"""Declarative item pipeline (``kind: http`` / ``kind: yfinance``).

    items -> request (URL template | yfinance call) -> decode
          -> parse (pure parser, unchanged) -> assign -> combine -> post

Templates: ``{name}`` reads the item, ``{cfg.a.b}`` the config,
``{s.key}`` a resolved spec setting, ``{now.year}`` / ``{utcnow.year}``
the clock; ``{x-7}`` / ``{x+1}`` integer offsets; filters
``{x|upper}``, ``{x|lower}``, ``{x|replace:.:_}``. A string that is a
single placeholder yields the raw value (dicts and lists included).
"""
from __future__ import annotations

import io
import itertools
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .engine import FetchContext, cfg_get, output_path, resolve, \
    setting_value

_PH = re.compile(r"\{([^{}]+)\}")
_OFFSET = re.compile(r"^(.*?)([+-]\d+)$")


def _lookup(expr: str, env: dict):
    expr = expr.strip()
    filters = expr.split("|")
    head, flt = filters[0].strip(), filters[1:]
    off = 0
    m = _OFFSET.match(head)
    if m and m.group(1):
        head, off = m.group(1).strip(), int(m.group(2))
    parts = head.split(".")
    if parts[0] == "cfg":
        val = cfg_get(env["cfg"], ".".join(parts[1:]))
    else:
        if parts[0] not in env:
            raise KeyError(f"template field {parts[0]!r} not defined")
        val = env[parts[0]]
        for p in parts[1:]:
            val = val[p] if isinstance(val, dict) else getattr(val, p)
    if off:
        val = int(val) + off
    for f in flt:
        name, *args = f.strip().split(":")
        if name == "upper":
            val = str(val).upper()
        elif name == "lower":
            val = str(val).lower()
        elif name == "replace":
            val = str(val).replace(args[0], args[1])
        elif name == "rstrip":
            val = str(val).rstrip(args[0] if args else None)
        elif name == "strftime":
            val = val.strftime(":".join(args))
        elif name == "fmt":           # a config template: "x_{y}.csv"
            val = str(val).format(**{k: v for k, v in env.items()
                                     if not isinstance(v, dict)})
        else:
            raise ValueError(f"unknown template filter {name!r}")
    return val


def render(obj, env: dict):
    if isinstance(obj, str):
        m = _PH.fullmatch(obj)
        if m:
            return _lookup(m.group(1), env)
        return _PH.sub(lambda mm: str(_lookup(mm.group(1), env)), obj)
    if isinstance(obj, dict):
        if set(obj) <= {"cfg", "default"} and "cfg" in obj:
            return render(setting_value(env["cfg"], obj), env)
        return {k: render(v, env) for k, v in obj.items()}
    if isinstance(obj, list):
        return [render(v, env) for v in obj]
    return obj


def _base_env(ctx: FetchContext) -> dict:
    env = {"cfg": ctx.cfg, "now": datetime.now(),
           "utcnow": datetime.now(timezone.utc)}
    env["s"] = {}
    for k in ctx.spec.settings:
        v = ctx.setting(k)
        try:
            env["s"][k] = render(v, env)
        except (KeyError, AttributeError, ValueError):
            env["s"][k] = v       # literal braces: not a template
    return env


# ------------------------------------------------------------- items
def _gen_items(gen: dict, ctx: FetchContext, env: dict) -> list[dict]:
    name = gen.get("as", "item")
    if "product" in gen:
        parts = [_gen_items(g, ctx, env) for g in gen["product"]]
        out = [dict(itertools.chain.from_iterable(d.items() for d in combo))
               for combo in itertools.product(*parts)]
    elif "list" in gen:
        vals = render(gen["list"], env) if isinstance(gen["list"], (str, dict)) \
            else gen["list"]
        out = [{k: setting_value(ctx.cfg, x) for k, x in v.items()}
               if isinstance(v, dict) else {name: v} for v in vals]
    elif "cfg" in gen:
        vals = setting_value(ctx.cfg, {"cfg": gen["cfg"],
                                       "default": gen.get("default")}) or []
        if isinstance(vals, dict):
            out = [{"key": k, "value": v} for k, v in vals.items()]
        else:
            out = [{name: v} for v in vals]
    elif "range" in gen:
        r = render(gen["range"], env)
        lo, hi = int(r["start"]), int(r["stop"])
        stop = hi + 1 if gen.get("inclusive", True) else hi
        out = [{name: y} for y in range(lo, stop)]
    elif "universe" in gen:
        out = [{name: t} for t in universe_tickers(ctx,
                                                   upper=gen.get("upper"))]
    else:
        raise ValueError(f"{ctx.spec.id}: unknown item generator {gen}")
    for it in out:
        for k, v in (gen.get("fields") or {}).items():
            it[k] = render(v, {**env, **it})
        if gen.get("required"):
            it["_required"] = True
    return out


def universe_tickers(ctx: FetchContext, upper: bool | None = None
                     ) -> list[str]:
    """Explicit ``--symbols`` or the local universe snapshot."""
    if ctx.tickers:
        want = list(ctx.tickers)
    else:
        from ..universe import load_universe
        want = load_universe()["ticker"].tolist()
    return [t.upper() for t in want] if upper else want


def items(spec, ctx: FetchContext, env: dict) -> list[dict]:
    out: list[dict] = []
    for gen in spec.pipeline.items or [{"list": [{}]}]:
        out += _gen_items(gen, ctx, env)
    return out


# ------------------------------------------------------------- decode
def _first_csv(content: bytes) -> bytes:
    zf = zipfile.ZipFile(io.BytesIO(content))
    name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
    return zf.read(name)


def decode(p, reply_or_obj, encoding: str):
    if p.decode in ("frame", "object"):
        return reply_or_obj
    content = reply_or_obj.content
    if p.decode == "bytes":
        return content
    if p.decode == "json":
        return json.loads(content)
    if p.decode == "zip_text":
        return _first_csv(content).decode(encoding, "replace" if
                                          encoding == "utf-8" else "strict")
    return content.decode(encoding, "replace")


# ------------------------------------------------------------- run
def run_pipeline(spec, ctx: FetchContext):
    p = spec.pipeline
    env = _base_env(ctx)
    per_item_out = spec.outputs[0] if spec.outputs[0].path and \
        "{" in spec.outputs[0].path else None
    results: list = []
    its = items(spec, ctx, env)
    for it in its:
        ienv = {**env, **it}
        label = " ".join(str(v) for k, v in it.items()
                         if not k.startswith("_") and not isinstance(
                             v, (dict, list)) and k not in ("url", "parse")
                         )[:80] or spec.id
        try:
            if spec.kind == "yfinance":
                payload = ctx.yf(ienv["ticker"], p.call,
                                 **render(p.call_args, ienv))
            else:
                reply = ctx.get(render(it.get("url", p.url), ienv),
                                params=render(p.params, ienv) or None,
                                method=p.method,
                                json_body=render(p.json_body, ienv),
                                endpoint=spec.id)
                if reply is None:       # expected 404: nothing there
                    if it.get("_required"):
                        raise RuntimeError(f"{spec.id}: required item "
                                           f"{label} not found (404)")
                    continue
                payload = decode(p, reply, p.encoding)
            fn = resolve(it.get("parse", p.parse))
            got = fn(payload, **render(p.parse_args, ienv))
            if got is None:
                continue
            if isinstance(got, pd.DataFrame) and p.assign:
                got = got.assign(**render(p.assign, ienv))
            if per_item_out is not None:
                path = output_path(spec, per_item_out.model_copy(
                    update={"path": render(per_item_out.path, ienv)}),
                    ctx.cfg)
                path.parent.mkdir(parents=True, exist_ok=True)
                got.to_parquet(path)
            results.append(got)
            ctx.item(True)
            ctx.log.info("%s %s ok (%d rows)", spec.id, label, len(got))
        except Exception as e:  # noqa: BLE001 - per-item tolerance
            if p.item_errors == "fail" or it.get("_required"):
                raise
            ctx.item(False)
            ctx.log.warning("%s %s skipped: %s", spec.id, label,
                            str(e)[:200])
    if per_item_out is not None:
        return _per_item_finish(spec, ctx, its)
    if not results:
        if p.if_empty == "raise":
            raise RuntimeError(f"{spec.id}: nothing fetched")
        return pd.DataFrame()
    out = _combine(p.combine, results)
    for step in p.post:
        out = _post(step, out)
    return out


def _per_item_finish(spec, ctx: FetchContext, its: list[dict]):
    """Per-item files (benchmarks/<ticker>.parquet): on total failure a
    schema-only ``empty_file`` keeps the raw view alive."""
    from .engine import empty_frame

    out = spec.outputs[0]
    d = ctx.data_dir / Path(out.path).parent
    d.mkdir(parents=True, exist_ok=True)
    ctx.info["paths"] = {out.name or out.dataset: str(d)}
    if its and not any(d.glob("*.parquet")):
        empty_frame(out).to_parquet(d / ctx.setting("empty_file",
                                                    "_empty.parquet"))
        ctx.log.warning("wrote schema-only %s/%s", d.name,
                        ctx.setting("empty_file", "_empty.parquet"))
    return None


def _combine(how: str, results: list):
    if how == "list":
        return results
    if how == "records":
        return pd.DataFrame([r for rows in results for r in rows])
    if how == "single":
        return results[0]
    if how == "concat_ignore_index":
        return pd.concat(results, ignore_index=True)
    return pd.concat(results)


def _post(step: dict, df):
    (op, arg), = step.items()
    if op == "call":
        if isinstance(arg, dict):
            return resolve(arg["fn"])(df, **arg.get("args", {}))
        return resolve(arg)(df)
    if op == "drop_duplicates":
        if isinstance(arg, dict):
            return df.drop_duplicates(**arg)
        return df.drop_duplicates(arg) if arg not in (True, None) \
            else df.drop_duplicates()
    if op == "sort_values":
        return df.sort_values(**arg) if isinstance(arg, dict) \
            else df.sort_values(arg)
    if op == "reset_index":
        return df.reset_index(drop=True)
    if op == "dropna":
        return df.dropna(**arg) if isinstance(arg, dict) else df.dropna()
    if op == "select":
        return df[list(arg)]
    raise ValueError(f"unknown post op {op!r}")


