"""``alpha-engine op``: a CLI generated from the ``@op`` registry.

    alpha-engine op list [--profile research]
    alpha-engine op describe [<op|dataset>] [--detail]
    alpha-engine op <name|alias> [--param value ...]

Parameters come from the op's request model: ``--snake-case`` (or
``--snake_case``) per field; ``bool`` fields take ``--flag/--no-flag``;
``list[...]`` fields take one or more values; ``dict`` fields take a JSON
object. The answer text (JSON for results) goes to stdout. Exit codes:
0 = result, 1 = the op answered with an error (its historical text on
stdout; contract errors as ``error: ...`` on stderr), 2 = usage /
argument validation error. Read ops run pinned to one snapshot, like
every other CLI read.
"""
from __future__ import annotations

import argparse
import json
import sys
import types
import typing
from typing import Any, get_args, get_origin

from ..core import registry
from ..core.ontology import OpError


def _base(ann: Any) -> tuple[Any, bool]:
    """(inner annotation, optional) for `X | None`."""
    origin = get_origin(ann)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in get_args(ann) if a is not type(None)]
        if len(args) == 1:
            return args[0], True
    return ann, False


def _json_obj(text: str) -> dict:
    val = json.loads(text)
    if not isinstance(val, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return val


def build_parser(spec: registry.OpSpec) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=f"alpha-engine op {spec.name}",
        description=spec.summary,
        epilog=(f"cost={spec.cost} profiles={','.join(sorted(spec.profiles))}"
                f" pit={spec.pit}"))
    for name, f in spec.request.model_fields.items():
        flags = [f"--{name.replace('_', '-')}"]
        if "_" in name:
            flags.append(f"--{name}")
        ann, optional = _base(f.annotation)
        kw: dict = {"dest": name, "help": f.description or None}
        if f.is_required():
            kw["required"] = True
        else:
            kw["default"] = f.default
        origin = get_origin(ann)
        if ann is bool:
            kw["action"] = argparse.BooleanOptionalAction
        elif origin is list:
            (item,) = get_args(ann) or (str,)
            kw.update(nargs="+", type=item)
        elif ann is dict or origin is dict:
            kw["type"] = _json_obj
            kw["metavar"] = "JSON"
        elif ann in (int, float, str):
            kw["type"] = ann
        if optional and not f.is_required():
            kw["default"] = None if f.default is None else f.default
        ap.add_argument(*flags, **kw)
    return ap


def _list(profile: str | None) -> int:
    try:
        names = set(registry.names(profile))
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    for spec in registry.all_ops():
        if spec.name not in names:
            continue
        print(f"{spec.name:<30} {spec.cost:<6} "
              f"{','.join(sorted(spec.profiles)):<22} {spec.summary}")
    return 0


def run(spec: registry.OpSpec, args: dict) -> int:
    from pydantic import ValidationError
    try:
        req = spec.request.model_validate(args)
    except ValidationError as e:
        print(str(e), file=sys.stderr)
        return 2
    pin = None
    if spec.cost != "write":
        try:
            from ..store import pinned
            pin = pinned()
            pin.__enter__()
        except Exception:  # noqa: BLE001 - legacy layout / no snapshot
            pin = None
    try:
        out = registry.invoke(spec, req)
    except OpError as e:
        if e.render == "raise":
            print(f"error: {e.message}", file=sys.stderr)
        else:
            print(e.text)
        return 1
    finally:
        if pin is not None:
            pin.__exit__(None, None, None)
    print(out)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0 if argv else 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "list":
        ap = argparse.ArgumentParser(prog="alpha-engine op list")
        ap.add_argument("--profile", default=None,
                        help="all | research | spark | admin (comma list)")
        return _list(ap.parse_args(rest).profile)
    if cmd == "describe" and rest and not rest[0].startswith("-"):
        # `op describe NAME` == the describe op with name=NAME
        rest = ["--name", rest[0], *rest[1:]]
    spec = registry.get(cmd)
    if spec is None:
        print(f"unknown op {cmd!r} (alpha-engine op list)", file=sys.stderr)
        return 2
    ns = build_parser(spec).parse_args(rest)
    return run(spec, vars(ns))
