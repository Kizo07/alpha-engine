"""Expression-based custom factor definitions.

A small, safe DSL mirroring classic factor-platform expression languages:
arithmetic (+,-,*,/,^), comparisons, scalar helpers (abs/min/max/log/exp/
sqrt/nvl/ifelse/nullif/isnull) and trailing-window functions written as
``@mavg(CLOSE, 1m)``, ``@mslope(CLOSE, 1y)`` etc. Windows accept trading-
calendar specs ('5d','2w','1m','1q','1y') translated to trading-day counts.

Example:
    expr = "@mzscore(CLOSE / @mavg(CLOSE, 1y) - 1, 3m)"
    panel = evaluate_expression(expr, {"CLOSE": prices})

Security: expressions are evaluated through a whitelisted AST walker --
no attribute access, no names outside the provided environment.
"""
from __future__ import annotations

import ast
import re

import numpy as np
import pandas as pd

from .prep import TRADING_DAYS

_TS_FUNCS = {
    "mcount", "msum", "mhigh", "mlow", "mavg", "mexpavg", "mstd",
    "mkurt", "mskew", "mgrowth", "mzscore", "mslope", "m2slope",
}

_SCALAR_FUNCS = {"abs", "min", "max", "pow", "log", "exp", "sqrt",
                 "nvl", "ifelse", "nullif", "isnull"}

_METHOD_WHITELIST = {"shift", "diff", "pct_change"}

_PERIOD_KEYWORDS = {"periods", "period"}

_TS_CALL_RE = re.compile(r"@([a-z0-9_]+)\(([^()]*)\)")


def _literal_int(node: ast.AST) -> int | None:
    """Return the int value of a literal node, else None.

    Handles ``Constant`` ints and unary ``+``/``-`` chains. Anything
    else (names, binops, calls, floats, bools) returns None so callers
    can fail closed -- the sign of a non-literal period is unprovable.
    Bools are deliberately excluded (``type(True) is bool``).
    """
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _literal_int(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    return None


def _validate_period_call(node: ast.Call) -> None:
    """Reject future (negative) or non-literal periods in whitelisted calls.

    Only ``shift``/``diff``/``pct_change`` reach here via _METHOD_WHITELIST.
    A missing period arg (pandas default 1) passes; ``shift(0)`` passes.
    Only the ``periods`` keyword (alias ``period``) is allowed: any other
    keyword (``freq``, ``axis``, ``fill_value``, ...) or extra positional
    argument is rejected fail-closed, since pandas would honour it as a
    time shift the period check cannot see (e.g. ``shift(freq="-2D")``
    leaks future values under a causal ``periods``).
    """
    if not isinstance(node.func, ast.Attribute):
        return
    method = node.func.attr
    if method not in _METHOD_WHITELIST:
        return
    if len(node.args) > 1:
        raise ValueError(
            f"future shift not allowed: {method}(<extra positional args>)"
            " — only a single periods argument is allowed")
    seen_period_kw = False
    for kw in node.keywords:
        if kw.arg is None:
            raise ValueError(
                f"future shift not allowed: {method}(**kwargs)"
                " — only the 'periods' keyword is allowed")
        if kw.arg not in _PERIOD_KEYWORDS:
            raise ValueError(
                f"future shift not allowed: {method}({kw.arg}=...)"
                " — only the 'periods' keyword is allowed; "
                "freq/axis/fill_value can shift in time unchecked")
        if seen_period_kw:
            raise ValueError(
                f"future shift not allowed: {method}(<duplicate period>)"
                " — pass 'periods' only once")
        seen_period_kw = True
    period_node: ast.AST | None = None
    if node.args:
        period_node = node.args[0]
    else:
        for kw in node.keywords:
            if kw.arg in _PERIOD_KEYWORDS:
                period_node = kw.value
                break
    if period_node is None:
        return
    val = _literal_int(period_node)
    if val is None:
        raise ValueError(
            f"future shift not allowed: {method}(<non-literal period>)"
            " — period must be a literal non-negative integer")
    if val < 0:
        raise ValueError(f"future shift not allowed: {method}({val})")


def _assert_tree_no_future_shifts(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            _validate_period_call(node)


def _assert_no_future_shifts(expression: str) -> None:
    """Validate that an expression contains no future shift.

    Scans both the rewritten (placeholder) tree and every ``@fn``
    argument sub-expression, since method calls can hide inside a
    timeseries window argument.
    """
    rewritten, subs = preprocess_timeseries(expression)
    _assert_tree_no_future_shifts(ast.parse(rewritten, mode="eval"))
    for _ph, _fn, argstr in subs:
        arg_expr = argstr.rsplit(",", 1)[0]
        _assert_tree_no_future_shifts(ast.parse(arg_expr, mode="eval"))


def _window_days(token: str) -> int:
    s = str(token).strip().lower().replace(" ", "")
    m = re.fullmatch(r"(\d+)([dwqmy])?[es]?", s)
    if not m:
        raise ValueError(f"invalid window spec: {token!r}")
    unit = m.group(2) or "d"  # bare number means trading days
    return max(1, int(m.group(1)) * TRADING_DAYS[unit])


def _rolling(x: pd.DataFrame, days: int, how: str) -> pd.DataFrame:
    r = x.rolling(days, min_periods=days)
    if how == "sum":
        return pd.DataFrame(r.sum())
    if how == "max":
        return pd.DataFrame(r.max())
    if how == "min":
        return pd.DataFrame(r.min())
    if how == "mean":
        return pd.DataFrame(r.mean())
    if how == "std":
        return pd.DataFrame(r.std())
    if how == "kurt":
        return pd.DataFrame(r.kurt())
    if how == "skew":
        return pd.DataFrame(r.skew())
    raise ValueError(how)


def _roll_vec(vals: np.ndarray, days: int) -> tuple[np.ndarray, int]:
    """Column-wise rolling sum with full-window requirement."""
    out = np.full_like(vals, np.nan)
    c = np.cumsum(np.nan_to_num(vals, nan=0.0), axis=0)
    out[days - 1:] = c[days - 1:] - np.vstack(
        [np.zeros((1, vals.shape[1])), c[:-days]])
    valid = np.cumsum(np.isfinite(vals), axis=0)
    vout = valid[days - 1:] - np.vstack(
        [np.zeros((1, vals.shape[1])), valid[:-days]])
    tail = out[days - 1:]
    tail[vout < days] = np.nan
    return out, days


def _ts_slope(y: pd.DataFrame, days: int, order: int = 1) -> pd.DataFrame:
    """Rolling polyfit coefficient on local time (1=slope, 2=acceleration).

    Uses rolling raw sums of y, y*t, y*t^2 (t = absolute bar index);
    the shift to local coordinates contributes only known constants,
    so no per-date loop is needed.
    """
    Y = y.to_numpy(dtype=float)
    T, N = Y.shape
    tg = np.arange(T, dtype=float)[:, None]
    sy, _ = _roll_vec(Y, days)
    stg, _ = _roll_vec(Y * tg, days)
    stg2, _ = _roll_vec(Y * tg * tg, days)

    # local-time Gram matrix for t' = 0..days-1 (rows: powers 0..order)
    tp = np.arange(days, dtype=float)
    basis = np.stack([np.ones(days), tp, tp ** 2])[: order + 1]
    Sinv = np.linalg.inv(basis @ basis.T)

    c = (tg - (days - 1)).reshape(-1, 1)  # t' = t - c
    # convert absolute moments to local moments
    m0 = sy
    m1 = stg - c * sy                       # sum y*t'
    m2 = stg2 - 2 * c * stg + (c ** 2) * sy  # sum y*t'^2
    rhs = np.stack([m0, m1, m2], axis=-1)[..., : order + 1]
    coef = np.einsum("ij,...j->...i", Sinv, rhs)
    out = coef[..., order]
    return pd.DataFrame(out, index=y.index, columns=y.columns)


def timeseries_apply(fn: str, arg_panel: pd.DataFrame, days: int) -> pd.DataFrame:
    """Apply a @-timeseries function over a trailing window."""
    if fn == "mcount":
        cnt = arg_panel.notna().astype(float).rolling(days, min_periods=days).sum()
        return pd.DataFrame(cnt)
    if fn == "msum":
        return _rolling(arg_panel, days, "sum")
    if fn == "mhigh":
        return _rolling(arg_panel, days, "max")
    if fn == "mlow":
        return _rolling(arg_panel, days, "min")
    if fn == "mavg":
        return _rolling(arg_panel, days, "mean")
    if fn == "mexpavg":
        return pd.DataFrame(
            arg_panel.ewm(span=days, adjust=False, min_periods=days).mean())
    if fn == "mstd":
        return _rolling(arg_panel, days, "std")
    if fn == "mkurt":
        return _rolling(arg_panel, days, "kurt")
    if fn == "mskew":
        return _rolling(arg_panel, days, "skew")
    if fn == "mgrowth":
        return pd.DataFrame(arg_panel / arg_panel.shift(days) - 1.0)
    if fn == "mzscore":
        mu = _rolling(arg_panel, days, "mean")
        sd = _rolling(arg_panel, days, "std")
        return pd.DataFrame((arg_panel - mu) / sd)
    if fn == "mslope":
        return _ts_slope(arg_panel, days, order=1)
    if fn == "m2slope":
        return _ts_slope(arg_panel, days, order=2)
    raise ValueError(f"unknown timeseries function @{fn}")


def _scalar_call(name: str, args: list) -> pd.DataFrame | pd.Series | float:
    if name == "abs":
        return args[0].abs() if hasattr(args[0], "abs") else abs(args[0])
    if name == "min":
        return reduce_min(args)
    if name == "max":
        return reduce_max(args)
    if name == "pow":
        return args[0] ** args[1]
    if name == "log":
        return np.log(args[0])
    if name == "exp":
        return np.exp(args[0])
    if name == "sqrt":
        return np.sqrt(args[0])
    if name == "nvl":  # coalesce
        a, b = args
        return b.where(a.isna(), a) if isinstance(a, pd.DataFrame) else \
            pd.Series(b).where(pd.Series(a).isna(), a)
    if name == "nullif":
        cond, x = args
        return x.mask(_truthy(cond))
    if name == "isnull":
        a = args[0]
        return a.isna()
    if name == "ifelse":
        cond, a, b = args
        mask = np.asarray(_truthy(cond), dtype=bool)
        ref = _ref_frame(cond, b, mask)
        vals = np.where(mask, float(a), float(b))
        return pd.DataFrame(vals, index=ref.index, columns=ref.columns)
    raise ValueError(f"unknown function {name}")


def reduce_min(args):
    out = args[0]
    for other in args[1:]:
        out = np.minimum(out, other)
    return out if isinstance(out, (pd.DataFrame, pd.Series)) else float(out)


def reduce_max(args):
    out = args[0]
    for other in args[1:]:
        out = np.maximum(out, other)
    return out if isinstance(out, (pd.DataFrame, pd.Series)) else float(out)


def _truthy(x):
    if isinstance(x, (pd.DataFrame, pd.Series)):
        return x.fillna(False).astype(bool)
    return bool(x)


def _ref_frame(*objs) -> pd.DataFrame:
    """First DataFrame (or Series-derived frame) among objs."""
    for o in objs:
        if isinstance(o, pd.DataFrame):
            return o
    for o in objs:
        if isinstance(o, pd.Series):
            return o.to_frame()
    raise ValueError("expression needs at least one panel operand")


class _Evaluator(ast.NodeVisitor):
    def __init__(self, env: dict):
        self.env = env

    def visit_Expression(self, node):
        return self.visit(node.body)

    def visit_Name(self, node):
        if node.id not in self.env:
            raise KeyError(f"unknown factor name: {node.id}")
        return self.env[node.id]

    def visit_Constant(self, node):
        return node.value

    def visit_BinOp(self, node):
        l = self.visit(node.left)
        r = self.visit(node.right)
        op = type(node.op)
        if op is ast.Add:
            return l + r
        if op is ast.Sub:
            return l - r
        if op is ast.Mult:
            return l * r
        if op is ast.Div:
            return l / r
        if op is ast.Pow:
            return l ** r
        if op is ast.Mod:
            return l % r
        raise ValueError(f"unsupported operator: {op.__name__}")

    def visit_UnaryOp(self, node):
        v = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.Not):
            return ~_truthy(v)
        raise ValueError("unsupported unary operator")

    def visit_Compare(self, node):
        l = self.visit(node.left)
        result = None
        for op, comp in zip(node.ops, node.comparators):
            r = self.visit(comp)
            if isinstance(op, ast.Lt):
                cur = l < r
            elif isinstance(op, ast.LtE):
                cur = l <= r
            elif isinstance(op, ast.Gt):
                cur = l > r
            elif isinstance(op, ast.GtE):
                cur = l >= r
            elif isinstance(op, ast.Eq):
                cur = l == r
            elif isinstance(op, ast.NotEq):
                cur = l != r
            else:
                raise ValueError("unsupported comparison")
            result = cur if result is None else _truthy(result) & _truthy(cur)
            l = r
        return result

    def visit_Attribute(self, node):
        """Whitelisted panel methods: CLOSE.shift(1), X.diff(5),
        X.pct_change(21); arbitrary attribute access stays forbidden."""
        if not isinstance(node.attr, str) or \
                node.attr not in _METHOD_WHITELIST:
            raise ValueError(f"method not allowed: .{getattr(node, 'attr', '?')}")
        target = self.visit(node.value)
        return getattr(target, node.attr)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Attribute):
            method = getattr(node.func, "attr", None)
            if method in _METHOD_WHITELIST:
                _validate_period_call(node)
            obj = self.visit(node.func)  # bound method via visit_Attribute
            if not callable(obj):
                raise ValueError("not callable")
            args = [self.visit(a) for a in node.args]
            kwargs: dict[str, object] = {}
            for kw in node.keywords:
                if kw.arg is None:
                    raise ValueError("**kwargs not allowed")
                kwargs[kw.arg] = self.visit(kw.value)
            # 'period' is a DSL alias for the pandas 'periods' kwarg.
            if "period" in kwargs:
                if "periods" in kwargs:
                    raise ValueError("pass 'periods' only once")
                kwargs["periods"] = kwargs.pop("period")
            return obj(*args, **kwargs)
        if not isinstance(node.func, ast.Name):
            raise ValueError("only plain function calls allowed")
        fname = node.func.id
        args = [self.visit(a) for a in node.args]
        if fname in _SCALAR_FUNCS:
            return _scalar_call(fname, args)
        raise ValueError(f"function not allowed: {fname}")

    def generic_visit(self, node):
        raise ValueError(f"unsupported syntax: {type(node).__name__}")


def preprocess_timeseries(expr: str) -> tuple[str, list[tuple[str, str, str]]]:
    """Replace innermost ``@fn(expr_str, window)`` calls with placeholders.

    Returns the rewritten expression and a list of (placeholder, fn,
    arg_string) triples in evaluation order (innermost first).
    """
    subs: list[tuple[str, str, str]] = []
    work = expr
    counter = 0
    while True:
        m = _TS_CALL_RE.search(work)
        if m is None:
            break
        fn, argstr = m.group(1), m.group(2)
        if fn not in _TS_FUNCS:
            raise ValueError(f"unknown timeseries function @{fn}")
        parts = [p.strip() for p in argstr.split(",")]
        if len(parts) != 2 or not parts[1]:
            raise ValueError(f"@{fn} expects (expression, window)")
        ph = f"__ts{counter}"
        subs.append((ph, fn, argstr))
        work = work[:m.start()] + ph + work[m.end():]
        counter += 1
    return work, subs


def evaluate_expression(expr: str, env: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Evaluate an expression over named input panels.

    env values must be aligned panels (dates x tickers). The result is the
    final panel; intermediate @-functions are applied innermost-first.
    """
    rewritten, subs = preprocess_timeseries(expr)
    eval_env: dict[str, pd.DataFrame | pd.Series] = {}
    for name, panel in env.items():
        eval_env[name.upper()] = panel
    # resolve ts placeholders innermost-first; args may reference earlier ones
    for ph, fn, argstr in subs:
        arg_expr, win = argstr.rsplit(",", 1)
        arg_val = _Evaluator(eval_env).visit(ast.parse(arg_expr, mode="eval"))
        days = _window_days(win)
        eval_env[ph] = timeseries_apply(
            fn, pd.DataFrame(arg_val), days)
    tree = ast.parse(rewritten, mode="eval")
    out = _Evaluator(eval_env).visit(tree)
    return pd.DataFrame(out)


class FactorRegistry:
    """Named custom factors persisted as a YAML spec."""

    def __init__(self, path):
        self.path = path
        self.factors: dict[str, str] = {}

    def define(self, name_or_expr: str, expression: str | None = None) -> str:
        """define('NAME=EXPR') or define('NAME', 'EXPR')."""
        if expression is None:
            if "=" not in name_or_expr:
                raise ValueError("expected 'NAME=EXPRESSION'")
            name, expression = name_or_expr.split("=", 1)
        else:
            name = name_or_expr
        name = name.strip()
        expression = expression.strip()
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
            raise ValueError(f"invalid factor name: {name!r}")
        preprocess_timeseries(expression)  # validate early
        ast.parse(preprocess_timeseries(expression)[0], mode="eval")
        _assert_no_future_shifts(expression)
        self.factors[name.upper()] = expression
        return self.factors[name.upper()]

    def drop(self, name: str) -> None:
        self.factors.pop(name.strip().upper(), None)

    def save(self) -> None:
        import yaml
        with open(self.path, "w") as f:
            yaml.safe_dump({"factors": self.factors}, f, sort_keys=True)

    @classmethod
    def load(cls, path) -> "FactorRegistry":
        import yaml
        reg = cls(path)
        try:
            with open(path) as f:
                data = yaml.safe_load(f) or {}
        except FileNotFoundError:
            return reg
        reg.factors = {str(k).upper(): str(v)
                       for k, v in (data.get("factors") or {}).items()}
        # Defence in depth: a stored future-shift factor must surface at
        # load, not mid-analysis. Non-destructive (file is never rewritten);
        # valid registries load unchanged.
        for _name, _expr in reg.factors.items():
            try:
                _assert_no_future_shifts(_expr)
            except ValueError as e:
                raise ValueError(f"stored factor {_name}: {e}") from e
        return reg

    def evaluate(self, name: str, env: dict[str, pd.DataFrame]) -> pd.DataFrame:
        key = name.strip().upper()
        if key not in self.factors:
            raise KeyError(f"unknown custom factor: {key}")
        return evaluate_expression(self.factors[key], env)


__all__ = [
    "evaluate_expression", "preprocess_timeseries", "timeseries_apply",
    "FactorRegistry", "_window_days",
]
