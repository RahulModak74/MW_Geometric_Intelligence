"""
Equation-based priors, the way a COMSOL user writes them.

    "voltage_v = current_a * resistance_ohm"      equality   -> residual lhs - rhs           (Gaussian tolerance)
    "temp_rise_c >= 0"                           inequality -> relu(rhs - lhs)              (zero inside, tolerance outside)
    "power_w <= 1.2 * voltage_v * current_a"     inequality -> relu(lhs - rhs)

Expressions use feature names, numbers, + - * / ** and the functions below. They are parsed with `ast` against a
whitelist; nothing is ever passed to eval/exec, so a typed equation cannot run code.
"""
from __future__ import annotations

import ast
from typing import Callable, Dict, List

import torch
import torch.nn.functional as F

FUNCS = {"exp": torch.exp, "log": torch.log, "sqrt": torch.sqrt, "abs": torch.abs, "sin": torch.sin, "cos": torch.cos,
         "tanh": torch.tanh}
CONSTS = {"pi": 3.141592653589793, "e": 2.718281828459045}
_BIN = {ast.Add: torch.add, ast.Sub: torch.sub, ast.Mult: torch.mul, ast.Div: torch.div, ast.Pow: torch.pow}


class EquationError(ValueError):
    pass


def _check(node, names: set):
    if isinstance(node, ast.Expression):
        return _check(node.body, names)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        _check(node.left, names); _check(node.right, names); return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        _check(node.operand, names); return
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return
    if isinstance(node, ast.Name):
        if node.id not in names and node.id not in CONSTS:
            raise EquationError(f"unknown name '{node.id}'")
        return
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCS and not node.keywords \
            and len(node.args) == 1:
        _check(node.args[0], names); return
    raise EquationError(f"not allowed in an equation: {ast.dump(node)[:60]}")


def _ev(node, x: Dict[str, torch.Tensor]):
    if isinstance(node, ast.Expression):
        return _ev(node.body, x)
    if isinstance(node, ast.BinOp):
        return _BIN[type(node.op)](_ev(node.left, x), _ev(node.right, x))
    if isinstance(node, ast.UnaryOp):
        v = _ev(node.operand, x)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        return x[node.id] if node.id in x else CONSTS[node.id]
    if isinstance(node, ast.Call):
        a = _ev(node.args[0], x)
        return FUNCS[node.func.id](a if torch.is_tensor(a) else torch.tensor(a))


def parse(equation: str, features: List[str]) -> dict:
    """Return {'op', 'lhs', 'rhs', 'names'} or raise EquationError."""
    s = equation.strip()
    for op in ("<=", ">=", "="):
        if op in s:
            lhs, rhs = s.split(op, 1)
            if op == "=" and ("<" in lhs or ">" in lhs):
                continue
            break
    else:
        raise EquationError("write it as  lhs = rhs,  lhs <= rhs  or  lhs >= rhs")
    trees = []
    for part in (lhs, rhs):
        if not part.strip():
            raise EquationError("both sides need an expression")
        try:
            t = ast.parse(part.strip(), mode="eval")
        except SyntaxError as e:
            raise EquationError(f"syntax: {e.msg}") from None
        _check(t, set(features))
        trees.append(t)
    used = sorted({n.id for t in trees for n in ast.walk(t) if isinstance(n, ast.Name) and n.id in features})
    return {"op": op, "lhs": trees[0], "rhs": trees[1], "names": used}


def residual_fn(equation: str, features: List[str]) -> Callable:
    p = parse(equation, features)

    def r(x: Dict[str, torch.Tensor], ctx=None) -> torch.Tensor:
        lhs, rhs = _ev(p["lhs"], x), _ev(p["rhs"], x)
        d = torch.as_tensor(lhs) - torch.as_tensor(rhs)
        if p["op"] == "=":
            out = d
        elif p["op"] == "<=":
            out = F.relu(d)
        else:
            out = F.relu(-d)
        B = next(iter(x.values())).shape[0]
        return out.expand(B).unsqueeze(-1) if out.dim() == 0 else out.unsqueeze(-1)
    return r
