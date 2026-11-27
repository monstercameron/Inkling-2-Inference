"""Deterministic code calculator, top-25 equation library, and sandboxed Python algorithm runner."""

from __future__ import annotations

import ast
import cmath
import json
import math
import os
import statistics
import subprocess
import sys
import time
from decimal import Decimal
from fractions import Fraction
from typing import Any

MAX_EXPR_CHARS = 2000
MAX_EXPR_NODES = 250
MAX_CODE_CHARS = 6000
MAX_CODE_NODES = 600
MAX_POWER_EXPONENT = 10000
MAX_FACTORIAL_INPUT = 2000
MAX_STDOUT_CHARS = 8000
MAX_TIMEOUT_SECONDS = 5.0

ALLOWED_PY_MODULES = frozenset({
    "math",
    "cmath",
    "statistics",
    "fractions",
    "decimal",
    "itertools",
    "functools",
    "collections",
    "random",
    "bisect",
    "heapq",
})

FORBIDDEN_NAMES = frozenset({
    "__import__",
    "__builtins__",
    "__loader__",
    "__spec__",
    "__file__",
    "__name__",
    "__package__",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "breakpoint",
    "memoryview",
    "bytearray",
    "type",
    "object",
    "super",
    "classmethod",
    "staticmethod",
    "property",
    "help",
    "exit",
    "quit",
})


def _safe_pow(base: Any, exp: Any, mod: Any = None) -> Any:
    if isinstance(exp, (int, float)) and abs(exp) > MAX_POWER_EXPONENT:
        raise ValueError(f"Exponent magnitude exceeds safe limit ({MAX_POWER_EXPONENT}).")
    if isinstance(base, (int, float)) and isinstance(exp, (int, float)) and abs(base) > 10 and exp > 500:
        raise ValueError("Power result would exceed safe numeric bounds.")
    return pow(base, exp) if mod is None else pow(base, exp, mod)


def _safe_factorial(n: int) -> int:
    if not isinstance(n, int) or n < 0:
        raise ValueError("factorial requires a non-negative integer.")
    if n > MAX_FACTORIAL_INPUT:
        raise ValueError(f"factorial input exceeds safe limit ({MAX_FACTORIAL_INPUT}).")
    return math.factorial(n)


SAFE_CALC_CONSTANTS: dict[str, Any] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "inf": math.inf,
    "nan": math.nan,
    "True": True,
    "False": False,
}

SAFE_CALC_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "pow": _safe_pow,
    "int": int,
    "float": float,
    "sqrt": math.sqrt,
    "cbrt": getattr(math, "cbrt", lambda x: math.copysign(abs(x) ** (1.0 / 3.0), x)),
    "exp": math.exp,
    "log": math.log,
    "ln": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "degrees": math.degrees,
    "radians": math.radians,
    "floor": math.floor,
    "ceil": math.ceil,
    "trunc": math.trunc,
    "factorial": _safe_factorial,
    "comb": math.comb,
    "perm": math.perm,
    "gcd": math.gcd,
    "lcm": math.lcm,
    "hypot": math.hypot,
    "erf": math.erf,
    "erfc": math.erfc,
    "gamma": math.gamma,
    "isclose": math.isclose,
    "mean": statistics.mean,
    "median": statistics.median,
    "stdev": statistics.stdev,
    "pstdev": statistics.pstdev,
    "variance": statistics.variance,
    "pvariance": statistics.pvariance,
}


def _to_json_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return str(val)
        return val
    if isinstance(val, complex):
        return {"real": val.real, "imag": val.imag, "formatted": f"{val.real:g}{val.imag:+g}i"}
    if isinstance(val, Decimal):
        return str(val)
    if isinstance(val, Fraction):
        return {"numerator": val.numerator, "denominator": val.denominator, "float": float(val)}
    if isinstance(val, (list, tuple)):
        return [_to_json_value(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _to_json_value(v) for k, v in val.items()}
    return str(val)


def evaluate_expression(
    expression: str,
    *,
    variables: dict[str, Any] | None = None,
    precision: int | None = None,
) -> dict[str, Any]:
    """Safely evaluate a math expression using a strict AST interpreter."""
    expr = str(expression or "").strip()
    if not expr:
        raise ValueError("Expression is required.")
    if len(expr) > MAX_EXPR_CHARS:
        raise ValueError(f"Expression exceeds max length ({MAX_EXPR_CHARS} chars).")
    # Allow user-friendly caret ^ only if unambiguous? Keep Python **, note ^ is bitwise XOR only on ints.
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid math expression syntax: {exc.msg}") from exc

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_EXPR_NODES:
        raise ValueError(f"Expression is too complex ({node_count} AST nodes).")

    env: dict[str, Any] = dict(SAFE_CALC_CONSTANTS)
    if isinstance(variables, dict):
        for k, v in variables.items():
            name = str(k).strip()
            if not name or name.startswith("_") or not name.isidentifier():
                raise ValueError(f"Invalid variable name: {k!r}")
            if isinstance(v, (int, float, bool)) or (isinstance(v, list) and all(isinstance(x, (int, float)) for x in v)):
                env[name] = v
            else:
                raise ValueError(f"Variable '{name}' must be a number or list of numbers.")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, complex, bool)):
                return node.value
            raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise ValueError(f"Unknown identifier: {node.id}")
        if isinstance(node, ast.List):
            return [_eval(el) for el in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(_eval(el) for el in node.elts)
        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.Not):
                return not operand
            raise ValueError("Unsupported unary operator.")
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            op = node.op
            if isinstance(op, ast.Add):
                return left + right
            if isinstance(op, ast.Sub):
                return left - right
            if isinstance(op, ast.Mult):
                return left * right
            if isinstance(op, ast.Div):
                return left / right
            if isinstance(op, ast.FloorDiv):
                return left // right
            if isinstance(op, ast.Mod):
                return left % right
            if isinstance(op, ast.Pow):
                return _safe_pow(left, right)
            raise ValueError("Unsupported binary operator.")
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            for op, comp in zip(node.ops, node.comparators):
                right = _eval(comp)
                ok = (
                    (left == right) if isinstance(op, ast.Eq)
                    else (left != right) if isinstance(op, ast.NotEq)
                    else (left < right) if isinstance(op, ast.Lt)
                    else (left <= right) if isinstance(op, ast.LtE)
                    else (left > right) if isinstance(op, ast.Gt)
                    else (left >= right) if isinstance(op, ast.GtE)
                    else None
                )
                if ok is None:
                    raise ValueError("Unsupported comparison operator.")
                if not ok:
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return _eval(node.body) if _eval(node.test) else _eval(node.orelse)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_CALC_FUNCS:
                raise ValueError(f"Unsupported function call: {ast.dump(node.func)}")
            fn = SAFE_CALC_FUNCS[node.func.id]
            args = [_eval(a) for a in node.args]
            kwargs = {kw.arg: _eval(kw.value) for kw in node.keywords if kw.arg}
            return fn(*args, **kwargs)
        raise ValueError(f"Unsupported expression construct: {type(node).__name__}")

    raw_result = _eval(tree)
    formatted = raw_result
    if isinstance(precision, int) and not isinstance(precision, bool) and 0 <= precision <= 15:
        if isinstance(raw_result, float) and math.isfinite(raw_result):
            formatted = round(raw_result, precision)
    return {
        "ok": True,
        "expression": expr,
        "result": _to_json_value(formatted),
        "exact_float": float(raw_result) if isinstance(raw_result, (int, float)) and math.isfinite(raw_result) else None,
    }


# ---------------------------------------------------------------------------
# Top 25 Most Common Equations Library
# ---------------------------------------------------------------------------

def _req_num(p: dict[str, Any], key: str) -> float:
    if key not in p or p[key] is None:
        raise ValueError(f"Missing required numeric parameter '{key}'.")
    val = float(p[key])
    if not math.isfinite(val):
        raise ValueError(f"Parameter '{key}' must be finite.")
    return val


def _opt_num(p: dict[str, Any], key: str) -> float | None:
    if key not in p or p[key] is None:
        return None
    val = float(p[key])
    if not math.isfinite(val):
        raise ValueError(f"Parameter '{key}' must be finite.")
    return val


def _req_list(p: dict[str, Any], key: str) -> list[float]:
    raw = p.get(key)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Parameter '{key}' must be a non-empty list of numbers.")
    out = [float(x) for x in raw]
    if any(not math.isfinite(x) for x in out):
        raise ValueError(f"All values in '{key}' must be finite.")
    return out


def _eq_quadratic_roots(p: dict[str, Any]) -> dict[str, Any]:
    a, b, c = _req_num(p, "a"), _req_num(p, "b"), _req_num(p, "c")
    if a == 0:
        raise ValueError("Coefficient 'a' cannot be 0 for a quadratic equation.")
    disc = b * b - 4 * a * c
    if disc >= 0:
        s = math.sqrt(disc)
        r1 = (-b + s) / (2 * a)
        r2 = (-b - s) / (2 * a)
        return {"discriminant": disc, "roots": [r1, r2], "complex": False}
    s = cmath.sqrt(disc)
    r1 = (-b + s) / (2 * a)
    r2 = (-b - s) / (2 * a)
    return {"discriminant": disc, "roots": [_to_json_value(r1), _to_json_value(r2)], "complex": True}


def _eq_pythagorean(p: dict[str, Any]) -> dict[str, Any]:
    a, b, c = _opt_num(p, "a"), _opt_num(p, "b"), _opt_num(p, "c")
    if a is not None and b is not None:
        return {"a": a, "b": b, "c": math.hypot(a, b)}
    if c is not None and a is not None:
        if c < abs(a):
            raise ValueError("Hypotenuse c must be >= leg a.")
        return {"a": a, "b": math.sqrt(c * c - a * a), "c": c}
    if c is not None and b is not None:
        if c < abs(b):
            raise ValueError("Hypotenuse c must be >= leg b.")
        return {"a": math.sqrt(c * c - b * b), "b": b, "c": c}
    raise ValueError("Provide any two of a, b, c.")


def _eq_distance_2d(p: dict[str, Any]) -> dict[str, Any]:
    x1, y1, x2, y2 = _req_num(p, "x1"), _req_num(p, "y1"), _req_num(p, "x2"), _req_num(p, "y2")
    return {"distance": math.hypot(x2 - x1, y2 - y1), "midpoint": [(x1 + x2) / 2.0, (y1 + y2) / 2.0]}


def _eq_slope_intercept(p: dict[str, Any]) -> dict[str, Any]:
    x1, y1, x2, y2 = _req_num(p, "x1"), _req_num(p, "y1"), _req_num(p, "x2"), _req_num(p, "y2")
    if x2 == x1:
        raise ValueError("Vertical line (x1 == x2) has undefined slope.")
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return {"slope": m, "intercept": b, "equation": f"y = {m:g}x + {b:g}"}


def _eq_circle_metrics(p: dict[str, Any]) -> dict[str, Any]:
    r = _req_num(p, "radius")
    if r < 0:
        raise ValueError("radius must be >= 0.")
    return {"radius": r, "diameter": 2 * r, "circumference": 2 * math.pi * r, "area": math.pi * r * r}


def _eq_sphere_metrics(p: dict[str, Any]) -> dict[str, Any]:
    r = _req_num(p, "radius")
    if r < 0:
        raise ValueError("radius must be >= 0.")
    return {"radius": r, "volume": (4.0 / 3.0) * math.pi * (r ** 3), "surface_area": 4.0 * math.pi * (r ** 2)}


def _eq_cylinder_metrics(p: dict[str, Any]) -> dict[str, Any]:
    r, h = _req_num(p, "radius"), _req_num(p, "height")
    if r < 0 or h < 0:
        raise ValueError("radius and height must be >= 0.")
    return {"volume": math.pi * r * r * h, "surface_area": 2 * math.pi * r * (r + h), "lateral_area": 2 * math.pi * r * h}


def _eq_percentage_change(p: dict[str, Any]) -> dict[str, Any]:
    old, new = _req_num(p, "old"), _req_num(p, "new")
    if old == 0:
        raise ValueError("'old' value cannot be 0.")
    diff = new - old
    pct = (diff / old) * 100.0
    return {"difference": diff, "percent_change": pct, "multiplier": new / old}


def _eq_compound_interest(p: dict[str, Any]) -> dict[str, Any]:
    P = _req_num(p, "principal")
    r = _req_num(p, "annual_rate")
    t = _req_num(p, "years")
    n = _opt_num(p, "compounds_per_year") or 12.0
    if n <= 0:
        raise ValueError("compounds_per_year must be > 0.")
    amount = P * ((1.0 + r / n) ** (n * t))
    return {"final_amount": amount, "interest_earned": amount - P, "effective_annual_rate": (1.0 + r / n) ** n - 1.0}


def _eq_continuous_growth(p: dict[str, Any]) -> dict[str, Any]:
    P = _req_num(p, "initial")
    r = _req_num(p, "rate")
    t = _req_num(p, "time")
    amount = P * math.exp(r * t)
    doubling = (math.log(2.0) / r) if r > 0 else None
    half_life = (-math.log(2.0) / r) if r < 0 else None
    return {"final_value": amount, "change": amount - P, "doubling_time": doubling, "half_life": half_life}


def _eq_loan_payment(p: dict[str, Any]) -> dict[str, Any]:
    P = _req_num(p, "principal")
    annual_rate = _req_num(p, "annual_rate")
    years = _req_num(p, "years")
    ppy = _opt_num(p, "payments_per_year") or 12.0
    if P < 0 or years <= 0 or ppy <= 0:
        raise ValueError("principal >= 0, years > 0, payments_per_year > 0 required.")
    N = int(round(years * ppy))
    i = annual_rate / ppy
    payment = (P / N) if i == 0 else P * (i * (1.0 + i) ** N) / ((1.0 + i) ** N - 1.0)
    total_paid = payment * N
    return {"payment": payment, "total_payments": N, "total_paid": total_paid, "total_interest": total_paid - P}


def _eq_cagr(p: dict[str, Any]) -> dict[str, Any]:
    start, end, years = _req_num(p, "start_value"), _req_num(p, "end_value"), _req_num(p, "years")
    if start <= 0 or end <= 0 or years <= 0:
        raise ValueError("start_value, end_value, and years must all be > 0.")
    rate = (end / start) ** (1.0 / years) - 1.0
    return {"cagr": rate, "cagr_percent": rate * 100.0}


def _eq_roi(p: dict[str, Any]) -> dict[str, Any]:
    gain, cost = _req_num(p, "gain"), _req_num(p, "cost")
    if cost == 0:
        raise ValueError("cost cannot be 0.")
    net = gain - cost
    return {"net_profit": net, "roi_ratio": net / cost, "roi_percent": (net / cost) * 100.0}


def _eq_descriptive_stats(p: dict[str, Any]) -> dict[str, Any]:
    vals = _req_list(p, "values")
    out: dict[str, Any] = {
        "count": len(vals),
        "sum": sum(vals),
        "mean": statistics.mean(vals),
        "median": statistics.median(vals),
        "min": min(vals),
        "max": max(vals),
        "range": max(vals) - min(vals),
        "pstdev": statistics.pstdev(vals),
        "pvariance": statistics.pvariance(vals),
    }
    if len(vals) >= 2:
        out["stdev"] = statistics.stdev(vals)
        out["variance"] = statistics.variance(vals)
    return out


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _eq_z_score(p: dict[str, Any]) -> dict[str, Any]:
    x, mu, sigma = _req_num(p, "x"), _req_num(p, "mean"), _req_num(p, "stdev")
    if sigma <= 0:
        raise ValueError("stdev must be > 0.")
    z = (x - mu) / sigma
    cdf = _normal_cdf(z)
    return {"z_score": z, "cdf": cdf, "percentile": cdf * 100.0}


def _eq_normal_pdf_cdf(p: dict[str, Any]) -> dict[str, Any]:
    x = _req_num(p, "x")
    mu = _opt_num(p, "mean") or 0.0
    sigma = _opt_num(p, "stdev") or 1.0
    if sigma <= 0:
        raise ValueError("stdev must be > 0.")
    z = (x - mu) / sigma
    pdf = math.exp(-0.5 * z * z) / (sigma * math.sqrt(2.0 * math.pi))
    cdf = _normal_cdf(z)
    return {"z": z, "pdf": pdf, "cdf": cdf, "survival": 1.0 - cdf}


def _eq_binomial_probability(p: dict[str, Any]) -> dict[str, Any]:
    n = int(_req_num(p, "n"))
    k = int(_req_num(p, "k"))
    prob = _req_num(p, "p")
    if n < 0 or k < 0 or k > n or n > 1000:
        raise ValueError("Require 0 <= k <= n <= 1000.")
    if not 0.0 <= prob <= 1.0:
        raise ValueError("p must be in [0, 1].")
    exact = math.comb(n, k) * (prob ** k) * ((1.0 - prob) ** (n - k))
    cum = sum(math.comb(n, i) * (prob ** i) * ((1.0 - prob) ** (n - i)) for i in range(k + 1))
    return {"pmf_exact": exact, "cdf_at_most_k": cum, "expected_value": n * prob, "variance": n * prob * (1.0 - prob)}


def _eq_linear_regression(p: dict[str, Any]) -> dict[str, Any]:
    xs, ys = _req_list(p, "x"), _req_list(p, "y")
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("x and y must be lists of equal length >= 2.")
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        raise ValueError("All x values are identical; slope is undefined.")
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    slope = sxy / sxx
    intercept = my - slope * mx
    r2 = (sxy * sxy) / (sxx * syy) if syy > 0 else 1.0
    return {"slope": slope, "intercept": intercept, "r_squared": r2, "r": math.copysign(math.sqrt(max(0.0, r2)), slope)}


def _eq_kinematics(p: dict[str, Any]) -> dict[str, Any]:
    v0 = _req_num(p, "v0")
    a = _req_num(p, "a")
    t = _req_num(p, "t")
    v = v0 + a * t
    dx = v0 * t + 0.5 * a * t * t
    return {"final_velocity": v, "displacement": dx, "average_velocity": (v0 + v) / 2.0}


def _eq_newtons_second_law(p: dict[str, Any]) -> dict[str, Any]:
    F, m, a = _opt_num(p, "F"), _opt_num(p, "m"), _opt_num(p, "a")
    if m is not None and a is not None:
        return {"F": m * a, "m": m, "a": a}
    if F is not None and m is not None:
        if m == 0:
            raise ValueError("Mass m cannot be 0.")
        return {"F": F, "m": m, "a": F / m}
    if F is not None and a is not None:
        if a == 0:
            raise ValueError("Acceleration a cannot be 0.")
        return {"F": F, "m": F / a, "a": a}
    raise ValueError("Provide any two of F, m, a.")


def _eq_energy(p: dict[str, Any]) -> dict[str, Any]:
    m = _req_num(p, "mass")
    v = _opt_num(p, "velocity") or 0.0
    h = _opt_num(p, "height") or 0.0
    g = _opt_num(p, "g") or 9.80665
    ke = 0.5 * m * v * v
    pe = m * g * h
    return {"kinetic_energy": ke, "potential_energy": pe, "total_mechanical_energy": ke + pe}


def _eq_ohms_law_power(p: dict[str, Any]) -> dict[str, Any]:
    V, I, R, P = _opt_num(p, "V"), _opt_num(p, "I"), _opt_num(p, "R"), _opt_num(p, "P")
    if V is not None and I is not None:
        if I == 0:
            raise ValueError("Current I cannot be 0 when computing R.")
        return {"V": V, "I": I, "R": V / I, "P": V * I}
    if V is not None and R is not None:
        if R == 0:
            raise ValueError("Resistance R cannot be 0.")
        I = V / R
        return {"V": V, "I": I, "R": R, "P": V * I}
    if I is not None and R is not None:
        V = I * R
        return {"V": V, "I": I, "R": R, "P": V * I}
    if P is not None and V is not None:
        if V == 0:
            raise ValueError("Voltage V cannot be 0.")
        I = P / V
        return {"V": V, "I": I, "R": (V / I) if I else None, "P": P}
    if P is not None and I is not None:
        if I == 0:
            raise ValueError("Current I cannot be 0.")
        V = P / I
        return {"V": V, "I": I, "R": V / I, "P": P}
    if P is not None and R is not None:
        if R <= 0 or P < 0:
            raise ValueError("R > 0 and P >= 0 required.")
        I = math.sqrt(P / R)
        return {"V": I * R, "I": I, "R": R, "P": P}
    raise ValueError("Provide any two of V, I, R, P.")


def _eq_ideal_gas_law(p: dict[str, Any]) -> dict[str, Any]:
    R = _opt_num(p, "R") or 8.314462618
    P, V, n, T = _opt_num(p, "P"), _opt_num(p, "V"), _opt_num(p, "n"), _opt_num(p, "T")
    missing = [k for k, val in (("P", P), ("V", V), ("n", n), ("T", T)) if val is None]
    if len(missing) != 1:
        raise ValueError("Provide exactly three of P, V, n, T to solve for the fourth.")
    m = missing[0]
    if m == "P":
        if V == 0:
            raise ValueError("Volume V cannot be 0.")
        P = (n * R * T) / V
    elif m == "V":
        if P == 0:
            raise ValueError("Pressure P cannot be 0.")
        V = (n * R * T) / P
    elif m == "n":
        if T == 0:
            raise ValueError("Temperature T cannot be 0.")
        n = (P * V) / (R * T)
    else:
        if n == 0:
            raise ValueError("Moles n cannot be 0.")
        T = (P * V) / (n * R)
    return {"P": P, "V": V, "n": n, "T": T, "R": R, "solved": m}


def _eq_temperature_convert(p: dict[str, Any]) -> dict[str, Any]:
    val = _req_num(p, "value")
    unit = str(p.get("from_unit") or "C").strip().upper()
    if unit in ("C", "CELSIUS"):
        c = val
    elif unit in ("F", "FAHRENHEIT"):
        c = (val - 32.0) * 5.0 / 9.0
    elif unit in ("K", "KELVIN"):
        c = val - 273.15
    else:
        raise ValueError("from_unit must be C, F, or K.")
    return {"celsius": c, "fahrenheit": c * 9.0 / 5.0 + 32.0, "kelvin": c + 273.15}


def _eq_bmi(p: dict[str, Any]) -> dict[str, Any]:
    w_kg = _opt_num(p, "weight_kg")
    h_m = _opt_num(p, "height_m")
    if w_kg is None and _opt_num(p, "weight_lb") is not None:
        w_kg = _req_num(p, "weight_lb") * 0.45359237
    if h_m is None and _opt_num(p, "height_cm") is not None:
        h_m = _req_num(p, "height_cm") / 100.0
    if h_m is None and _opt_num(p, "height_in") is not None:
        h_m = _req_num(p, "height_in") * 0.0254
    if w_kg is None or h_m is None or w_kg <= 0 or h_m <= 0:
        raise ValueError("Provide positive weight_kg/weight_lb and height_m/height_cm/height_in.")
    bmi = w_kg / (h_m * h_m)
    cat = "underweight" if bmi < 18.5 else ("normal" if bmi < 25.0 else ("overweight" if bmi < 30.0 else "obese"))
    return {"bmi": round(bmi, 2), "category": cat}


EQUATION_LIBRARY: dict[str, dict[str, Any]] = {
    "quadratic_roots": {"name": "Quadratic Formula", "formula": "x = (-b ± sqrt(b^2 - 4ac)) / (2a)", "params": ["a", "b", "c"], "fn": _eq_quadratic_roots},
    "pythagorean": {"name": "Pythagorean Theorem", "formula": "a^2 + b^2 = c^2", "params": ["any two of a, b, c"], "fn": _eq_pythagorean},
    "distance_2d": {"name": "2D Euclidean Distance", "formula": "d = sqrt((x2-x1)^2 + (y2-y1)^2)", "params": ["x1", "y1", "x2", "y2"], "fn": _eq_distance_2d},
    "slope_intercept": {"name": "Line Slope & Intercept", "formula": "y = mx + b", "params": ["x1", "y1", "x2", "y2"], "fn": _eq_slope_intercept},
    "circle_metrics": {"name": "Circle Area & Circumference", "formula": "A = pi*r^2, C = 2*pi*r", "params": ["radius"], "fn": _eq_circle_metrics},
    "sphere_metrics": {"name": "Sphere Volume & Surface Area", "formula": "V = 4/3*pi*r^3, S = 4*pi*r^2", "params": ["radius"], "fn": _eq_sphere_metrics},
    "cylinder_metrics": {"name": "Cylinder Volume & Surface Area", "formula": "V = pi*r^2*h, S = 2*pi*r*(r+h)", "params": ["radius", "height"], "fn": _eq_cylinder_metrics},
    "percentage_change": {"name": "Percentage Change", "formula": "%change = ((new - old) / old) * 100", "params": ["old", "new"], "fn": _eq_percentage_change},
    "compound_interest": {"name": "Compound Interest", "formula": "A = P*(1 + r/n)^(n*t)", "params": ["principal", "annual_rate", "years", "compounds_per_year?"], "fn": _eq_compound_interest},
    "continuous_growth": {"name": "Continuous Growth / Decay", "formula": "A = P * e^(r*t)", "params": ["initial", "rate", "time"], "fn": _eq_continuous_growth},
    "loan_payment": {"name": "Amortized Loan / Mortgage Payment", "formula": "M = P * i*(1+i)^N / ((1+i)^N - 1)", "params": ["principal", "annual_rate", "years", "payments_per_year?"], "fn": _eq_loan_payment},
    "cagr": {"name": "Compound Annual Growth Rate", "formula": "CAGR = (end / start)^(1/years) - 1", "params": ["start_value", "end_value", "years"], "fn": _eq_cagr},
    "roi": {"name": "Return on Investment", "formula": "ROI% = ((gain - cost) / cost) * 100", "params": ["gain", "cost"], "fn": _eq_roi},
    "descriptive_stats": {"name": "Descriptive Statistics", "formula": "mean, median, stdev, variance, min, max", "params": ["values"], "fn": _eq_descriptive_stats},
    "z_score": {"name": "Standard Z-Score & Percentile", "formula": "z = (x - mean) / stdev", "params": ["x", "mean", "stdev"], "fn": _eq_z_score},
    "normal_pdf_cdf": {"name": "Normal Distribution PDF & CDF", "formula": "N(mean, stdev^2)", "params": ["x", "mean?", "stdev?"], "fn": _eq_normal_pdf_cdf},
    "binomial_probability": {"name": "Binomial Probability", "formula": "P(X=k) = C(n,k) * p^k * (1-p)^(n-k)", "params": ["n", "k", "p"], "fn": _eq_binomial_probability},
    "linear_regression": {"name": "Simple Linear Regression (OLS)", "formula": "y = m*x + b, R^2", "params": ["x", "y"], "fn": _eq_linear_regression},
    "kinematics": {"name": "Constant-Acceleration Kinematics", "formula": "v = v0 + a*t, dx = v0*t + 0.5*a*t^2", "params": ["v0", "a", "t"], "fn": _eq_kinematics},
    "newtons_second_law": {"name": "Newton's Second Law", "formula": "F = m * a", "params": ["any two of F, m, a"], "fn": _eq_newtons_second_law},
    "kinetic_potential_energy": {"name": "Kinetic & Potential Energy", "formula": "KE = 0.5*m*v^2, PE = m*g*h", "params": ["mass", "velocity?", "height?", "g?"], "fn": _eq_energy},
    "ohms_law_power": {"name": "Ohm's Law & Electrical Power", "formula": "V = I*R, P = V*I", "params": ["any two of V, I, R, P"], "fn": _eq_ohms_law_power},
    "ideal_gas_law": {"name": "Ideal Gas Law", "formula": "P * V = n * R * T", "params": ["any three of P, V, n, T", "R?"], "fn": _eq_ideal_gas_law},
    "temperature_convert": {"name": "Temperature Conversion", "formula": "C <-> F <-> K", "params": ["value", "from_unit (C|F|K)"], "fn": _eq_temperature_convert},
    "bmi": {"name": "Body Mass Index (BMI)", "formula": "BMI = weight_kg / height_m^2", "params": ["weight_kg|weight_lb", "height_m|height_cm|height_in"], "fn": _eq_bmi},
}


def solve_equation(equation: str | None = None, params: dict[str, Any] | None = None, *, list_all: bool = False) -> dict[str, Any]:
    if list_all or not equation:
        catalog = [
            {"id": eq_id, "name": meta["name"], "formula": meta["formula"], "params": meta["params"]}
            for eq_id, meta in EQUATION_LIBRARY.items()
        ]
        return {"ok": True, "count": len(catalog), "equations": catalog}
    key = str(equation).strip().lower()
    if key not in EQUATION_LIBRARY:
        raise ValueError(f"Unknown equation '{equation}'. Available: {', '.join(EQUATION_LIBRARY.keys())}")
    meta = EQUATION_LIBRARY[key]
    res = meta["fn"](params if isinstance(params, dict) else {})
    return {
        "ok": True,
        "equation": key,
        "name": meta["name"],
        "formula": meta["formula"],
        "result": _to_json_value(res),
    }


# ---------------------------------------------------------------------------
# Sandboxed Python Algorithm Runner (AST validator + isolated subprocess)
# ---------------------------------------------------------------------------

def validate_safe_python(code: str) -> None:
    """Reject unsafe constructs, private/dunder attributes, and non-math imports before execution."""
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Python code is required.")
    if len(code) > MAX_CODE_CHARS:
        raise ValueError(f"Code exceeds max length ({MAX_CODE_CHARS} chars).")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"Python syntax error on line {exc.lineno}: {exc.msg}") from exc

    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_CODE_NODES:
        raise ValueError(f"Code exceeds max AST complexity ({MAX_CODE_NODES} nodes).")

    for node in nodes:
        if isinstance(node, (ast.With, ast.AsyncWith, ast.AsyncFunctionDef, ast.AsyncFor, ast.Await, ast.Global, ast.Nonlocal, ast.Delete)):
            raise ValueError(f"Disallowed Python syntax in math sandbox: {type(node).__name__}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in ALLOWED_PY_MODULES:
                    raise ValueError(f"Import '{alias.name}' is not allowed in the math sandbox.")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            if node.level != 0 or root not in ALLOWED_PY_MODULES:
                raise ValueError(f"Import from '{node.module}' is not allowed in the math sandbox.")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise ValueError(f"Access to private/dunder attribute '{node.attr}' is blocked.")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in FORBIDDEN_NAMES:
                raise ValueError(f"Identifier '{node.id}' is blocked in the math sandbox.")


_SANDBOX_HARNESS = r"""
import bisect, cmath, collections, decimal, fractions, functools, heapq, io, itertools, json, math, random, statistics, sys

ALLOWED = {
    "math": math, "cmath": cmath, "statistics": statistics, "fractions": fractions,
    "decimal": decimal, "itertools": itertools, "functools": functools,
    "collections": collections, "random": random, "bisect": bisect, "heapq": heapq,
}

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = str(name).split(".", 1)[0]
    if level != 0 or root not in ALLOWED:
        raise ImportError(f"Import '{name}' is blocked in math sandbox.")
    return ALLOWED[root]

def _safe_pow(a, b, mod=None):
    if isinstance(b, (int, float)) and abs(b) > 10000:
        raise ValueError("Exponent exceeds safe limit (10000).")
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a) > 10 and b > 500:
        raise ValueError("Power exceeds safe bounds.")
    return pow(a, b) if mod is None else pow(a, b, mod)

def _to_json(v, depth=0):
    if depth > 8:
        return str(v)
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return str(v) if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(v, complex):
        return {"real": v.real, "imag": v.imag, "formatted": f"{v.real:g}{v.imag:+g}i"}
    if isinstance(v, decimal.Decimal):
        return str(v)
    if isinstance(v, fractions.Fraction):
        return {"numerator": v.numerator, "denominator": v.denominator, "float": float(v)}
    if isinstance(v, (list, tuple)):
        return [_to_json(x, depth + 1) for x in v[:2000]]
    if isinstance(v, set):
        return [_to_json(x, depth + 1) for x in sorted(v, key=str)[:2000]]
    if isinstance(v, dict):
        return {str(k): _to_json(val, depth + 1) for k, val in list(v.items())[:500]}
    return str(v)

payload = json.loads(sys.stdin.read())
code = payload["code"]
inputs = payload.get("inputs") or {}

stdout_buf = io.StringIO()
def _safe_print(*args, sep=" ", end="\n"):
    if stdout_buf.tell() < 8000:
        stdout_buf.write(sep.join(str(a) for a in args) + end)

safe_builtins = {
    "__import__": _safe_import,
    "abs": abs, "all": all, "any": any, "bool": bool, "complex": complex,
    "dict": dict, "divmod": divmod, "enumerate": enumerate, "filter": filter,
    "float": float, "frozenset": frozenset, "int": int, "isinstance": isinstance,
    "len": len, "list": list, "map": map, "max": max, "min": min,
    "pow": _safe_pow, "print": _safe_print, "range": range, "reversed": reversed,
    "round": round, "set": set, "slice": slice, "sorted": sorted, "str": str,
    "sum": sum, "tuple": tuple, "zip": zip,
    "ValueError": ValueError, "ZeroDivisionError": ZeroDivisionError,
    "ArithmeticError": ArithmeticError, "TypeError": TypeError, "IndexError": IndexError,
}

env = {
    "__builtins__": safe_builtins,
    "math": math, "cmath": cmath, "statistics": statistics,
    "fractions": fractions, "Fraction": fractions.Fraction,
    "decimal": decimal, "Decimal": decimal.Decimal,
    "itertools": itertools, "functools": functools,
    "collections": collections, "random": random, "bisect": bisect, "heapq": heapq,
    "inputs": inputs,
}
for k, v in inputs.items():
    if isinstance(k, str) and k.isidentifier() and not k.startswith("_"):
        env[k] = v

try:
    exec(compile(code, "<math_sandbox>", "exec"), env, env)
    res = env.get("result")
    if res is None and callable(env.get("solve")):
        res = env["solve"](inputs)
    out = {"ok": True, "result": _to_json(res), "stdout": stdout_buf.getvalue()[:8000]}
except Exception as exc:
    out = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "stdout": stdout_buf.getvalue()[:8000]}
sys.stdout.write(json.dumps(out, ensure_ascii=False))
"""


def run_safe_python(
    code: str,
    *,
    inputs: dict[str, Any] | None = None,
    timeout_seconds: float = 3.0,
) -> dict[str, Any]:
    """Validate and run a pure-math Python algorithm inside an isolated, time-bounded subprocess."""
    validate_safe_python(code)
    timeout = max(0.2, min(MAX_TIMEOUT_SECONDS, float(timeout_seconds or 3.0)))
    stdin_payload = json.dumps({"code": code, "inputs": inputs if isinstance(inputs, dict) else {}}, ensure_ascii=False)

    # Minimal clean environment (no API keys or user secrets leaked into the sandbox).
    clean_env: dict[str, str] = {"PYTHONIOENCODING": "utf-8"}
    for key in ("SYSTEMROOT", "WINDIR", "PATH"):
        if key in os.environ:
            clean_env[key] = os.environ[key]

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _SANDBOX_HARNESS],
            input=stdin_payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
            env=clean_env,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"Math algorithm timed out after {timeout:.1f}s.") from exc

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if proc.returncode != 0 and not proc.stdout.strip():
        raise RuntimeError(f"Math sandbox exited with code {proc.returncode}: {proc.stderr.strip()[:300]}")
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid sandbox output: {proc.stdout[:200]}") from exc
    if not parsed.get("ok"):
        raise ValueError(parsed.get("error") or "Math algorithm failed.")
    return {
        "ok": True,
        "result": parsed.get("result"),
        "stdout": parsed.get("stdout") or "",
        "elapsed_ms": elapsed_ms,
    }


MATH_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "math_calc",
            "description": (
                "Evaluate ANY arithmetic, algebraic, scientific, percentage, or statistical expression in code. "
                "ALWAYS use this (never mental math) for sums, products, divisions, powers, roots, logs, trig, "
                "combinatorics, and quick calculations. Supports optional variables dict and precision."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Math expression using Python operators (e.g. '14 * 7', 'sqrt(3**2 + 4**2)', 'mean([12, 18, 25])').",
                    },
                    "variables": {
                        "type": "object",
                        "description": "Optional map of variable names to numbers or number lists referenced in expression.",
                    },
                    "precision": {
                        "type": "integer",
                        "description": "Optional decimal places to round float results (0-15).",
                    },
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "math_equation",
            "description": (
                "Compute any of the 25 built-in common equations (quadratic_roots, pythagorean, distance_2d, "
                "slope_intercept, circle_metrics, sphere_metrics, cylinder_metrics, percentage_change, "
                "compound_interest, continuous_growth, loan_payment, cagr, roi, descriptive_stats, z_score, "
                "normal_pdf_cdf, binomial_probability, linear_regression, kinematics, newtons_second_law, "
                "kinetic_potential_energy, ohms_law_power, ideal_gas_law, temperature_convert, bmi). "
                "Set list_all=true to list all 25 equations and their parameter names."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "equation": {
                        "type": "string",
                        "enum": list(EQUATION_LIBRARY.keys()),
                        "description": "Equation identifier from the 25-equation library.",
                    },
                    "params": {
                        "type": "object",
                        "description": "Named numeric/list parameters for the selected equation.",
                    },
                    "list_all": {
                        "type": "boolean",
                        "description": "List all 25 built-in equations with formulas and required params.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "math_python",
            "description": (
                "Run a custom pure-Python numerical algorithm in an isolated, safe, time-bounded math sandbox "
                "(supports math, cmath, statistics, fractions, decimal, itertools, functools, collections, random, "
                "bisect, heapq; no file/network/OS access). Assign the final answer to `result = ...` (or define `solve(inputs)`)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Safe Python algorithm code that assigns `result = ...`.",
                    },
                    "inputs": {
                        "type": "object",
                        "description": "Optional JSON inputs exposed as `inputs` and matching variable names.",
                    },
                    "timeout_seconds": {
                        "type": "number",
                        "description": "Execution timeout in seconds (0.2 to 5.0, default 3.0).",
                    },
                },
                "required": ["code"],
            },
        },
    },
]


def call_math_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    args = arguments if isinstance(arguments, dict) else {}
    if name == "math_calc":
        return evaluate_expression(
            str(args.get("expression") or ""),
            variables=args.get("variables") if isinstance(args.get("variables"), dict) else None,
            precision=args.get("precision"),
        )
    if name == "math_equation":
        return solve_equation(
            equation=args.get("equation"),
            params=args.get("params") if isinstance(args.get("params"), dict) else None,
            list_all=bool(args.get("list_all", False)),
        )
    if name == "math_python":
        return run_safe_python(
            str(args.get("code") or ""),
            inputs=args.get("inputs") if isinstance(args.get("inputs"), dict) else None,
            timeout_seconds=float(args.get("timeout_seconds") or 3.0),
        )
    raise ValueError(f"Unknown math tool: {name}")
