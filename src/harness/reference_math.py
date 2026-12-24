"""Small public definitions compiled independently of the submitted program.

No candidate expressions, generated code or hidden test data run in this module.
A converged reference is a numerical observation, not an error bound.
"""

import ast
import math
import re
from dataclasses import dataclass
from decimal import Decimal, Inexact, Underflow, localcontext
from itertools import combinations, pairwise

# Deliberately narrow phrases: the definition must be part of the task.
TERMS = {
    "euclidean norm": "norm",
    "l2 norm": "norm",
    "l1 norm": "l1",
    "arithmetic mean": "mean",
    "population variance": "variance",
    "population standard deviation": "stdev",
    "sum of squares": "sumsq",
    "root mean square": "rms",
    "geometric mean": "gmean",
    "sum of absolute values": "l1",
    "median": "median",
    "sum": "sum",
    "product": "prod",
    "range (maximum minus minimum)": "spread",
    "number of distinct elements": "distinct",
    "number of inversions": "inversions",
    "longest strictly increasing subsequence length": "lis",
    "sorted list in ascending order": "sorted",
}
OPS = frozenset(TERMS.values()) | {
    "min",
    "max",
    "count",
    "sqrt",
    "ln",
    "exp",
    "abs",
    "dot",
}
DOMAINS = r"(?:(?:nonempty )?(?:real vectors|integer lists)|real numbers|integers)"
FN = r"(?:[a-zA-Z]\w*\.)?[a-zA-Z]\w*"
HEADER = rf"({FN})\((x(?:,\s*y)?)\)"
FORMULA = re.compile(rf"{HEADER}\s*(~=|==)\s*(.+?) for all ({DOMAINS})\.?", re.ASCII)
DEFINITION = re.compile(
    rf"(?:[Ii]mplement )?{HEADER} (?:returns|computes|is) (?:the )?(.+?) for all ({DOMAINS})\.?",
    re.ASCII,
)
PROSE = re.compile(
    rf"(?:^|[.]\s+)[Ii]mplement ({FN})\(x\)(?:, | returning | which returns )(?:the )?([a-zA-Z0-9 ]+) of (?:a |an )?(nonempty )?list of (?:finite )?(floats|integers)\.",
    re.ASCII,
)
LEVELS = (28, 56, 112, 224, 448, 896)


@dataclass(frozen=True)
class Definition:
    name: str
    arguments: tuple
    domain: str
    expr: tuple
    relation: str


def term(node, variables, source):
    if isinstance(node, ast.Name) and node.id in variables:
        return ("arg", node.id)
    if (
        isinstance(node, ast.Constant)
        and type(node.value) in (float, int)
        and abs(node.value) <= 1000
    ):
        literal = ast.get_source_segment(source, node)
        if not literal or not re.fullmatch(r"[0-9.eE+-]+", literal):
            raise ValueError
        value = Decimal(literal)
        if value and not -300 <= value.adjusted() <= 3:
            raise ValueError
        return ("num", str(value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return ("neg", term(node.operand, variables, source))
    if isinstance(node, ast.Tuple) and 1 <= len(node.elts) <= 4:
        return ("tuple", *(term(item, variables, source) for item in node.elts))
    if isinstance(node, ast.BinOp):
        op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}.get(
            type(node.op)
        )
        if op:
            return (
                op,
                term(node.left, variables, source),
                term(node.right, variables, source),
            )
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and not node.keywords
    ):
        name = node.func.id
        if name in OPS and len(node.args) == (2 if name == "dot" else 1):
            return (name, *(term(a, variables, source) for a in node.args))
    raise ValueError("unsupported definition")


def definitions(task):
    """Recognize definitions, never guess semantics from a function's name."""
    for m in PROSE.finditer(task):
        name, phrase, prefix, kind = m.groups()
        op = TERMS.get(phrase.lower())
        if op:
            yield Definition(
                name,
                ("x",),
                (prefix or "")
                + ("real vectors" if kind == "floats" else "integer lists"),
                (op, ("arg", "x")),
                "~="
                if kind == "floats"
                or op in {"mean", "norm", "variance", "stdev", "rms", "gmean", "median"}
                else "==",
            )
    for line in task.splitlines():
        line = line.strip()
        if len(line) > 200 or "#" in line:
            continue
        if m := DEFINITION.fullmatch(line):
            name, params, phrase, domain = m.groups()
            op = TERMS.get(phrase.lower())
            if not op or params != "x":
                continue
            expr = (op, ("arg", "x"))
            relation = (
                "~="
                if "real" in domain
                or op in {"mean", "norm", "variance", "stdev", "rms", "gmean", "median"}
                else "=="
            )
        elif line.startswith("Reference: ") and (m := FORMULA.fullmatch(line[11:])):
            name, params, relation, text, domain = m.groups()
            try:
                tree = ast.parse(text.strip(), mode="eval").body
                if sum(1 for _ in ast.walk(tree)) > 36:
                    continue
                expr = term(tree, params.replace(" ", "").split(","), text.strip())
            except (ValueError, SyntaxError, RecursionError, ArithmeticError):
                continue
            # The existing project checker owns simple identities.
            if expr[0] in ("arg", "num"):
                continue
        else:
            continue
        yield Definition(
            name, tuple(params.replace(" ", "").split(",")), domain, expr, relation
        )


def decimalize(x):
    if type(x) is list:
        return tuple(decimalize(v) for v in x)
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError
    return Decimal(x)


def compute(expr, env):
    op, *args = expr
    if op == "arg":
        return env[args[0]]
    if op == "num":
        return Decimal(args[0])
    if op == "tuple":
        return tuple(compute(item, env) for item in args)
    x = compute(args[0], env)
    if len(args) == 2:
        y = compute(args[1], env)
        if op == "dot":
            return sum((a * b for a, b in zip(x, y, strict=True)), Decimal(0))
        if op == "+":
            return x + y
        if op == "-":
            return x - y
        if op == "*":
            return x * y
        if op == "/":
            return x / y
        raise ValueError
    if op == "neg":
        return -x
    if op == "abs":
        return abs(x)
    if op == "sqrt":
        return x.sqrt()
    if op == "ln":
        return x.ln()
    if op == "exp":
        return x.exp()
    if type(x) is not tuple or len(x) > 32:
        raise ValueError
    n = len(x)
    if op == "count":
        return Decimal(n)
    if op == "distinct":
        return Decimal(len(set(x)))
    if op == "sorted":
        return tuple(sorted(x))
    if op == "inversions":
        return Decimal(sum(a > b for i, a in enumerate(x) for b in x[i + 1 :]))
    if op == "lis":
        if n > 12:
            raise ValueError
        return Decimal(
            next(
                k
                for k in range(n, -1, -1)
                if any(
                    all(a < b for a, b in pairwise(seq)) for seq in combinations(x, k)
                )
            )
        )
    if op == "median":
        z = sorted(x)
        return (z[n // 2] + z[(n - 1) // 2]) / 2
    if op == "spread":
        return max(x) - min(x)
    if op == "min":
        return min(x)
    if op == "max":
        return max(x)
    if op == "sum":
        return sum(x, Decimal(0))
    if op == "l1":
        return sum(map(abs, x), Decimal(0))
    if op == "prod":
        return math.prod(x, start=Decimal(1))
    if op == "gmean":
        if any(v < 0 for v in x):
            raise ValueError
        return math.prod(x, start=Decimal(1)) ** (Decimal(1) / n)
    if op in ("norm", "sumsq", "rms"):
        q = sum((v * v for v in x), Decimal(0))
        if op == "sumsq":
            return q
        return (q / n if op == "rms" else q).sqrt()
    if op == "mean":
        return sum(x, Decimal(0)) / n
    if op in ("variance", "stdev"):
        # Pairwise differences avoid the algorithm used by most online accumulators.
        v = sum(((a - b) ** 2 for i, a in enumerate(x) for b in x[:i]), Decimal(0)) / (
            n * n
        )
        return v.sqrt() if op == "stdev" else v
    raise ValueError


def stable(a, b):
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(stable(u, v) for u, v in zip(a, b))
    return a == b or abs(a - b) <= max(abs(a), abs(b)) * Decimal("1e-20")


def literals(expr):
    if expr[0] == "num":
        yield Decimal(expr[1])
    for sub in expr[1:]:
        if isinstance(sub, tuple):
            yield from literals(sub)


def contains_zero(value):
    return any(map(contains_zero, value)) if isinstance(value, tuple) else not value


def reference(spec, env, *, levels=LEVELS):
    """Converge at two successive precisions, guarding against repeated false zeros."""
    try:
        values = {k: decimalize(v) for k, v in env.items()}
        flat = [
            t for v in values.values() for t in (v if type(v) is tuple else (v,)) if t
        ]
        orders = [v.adjusted() for v in (*flat, *literals(spec.expr)) if v] + [0]
        # Include the unit scale and guards for products and subtraction.
        floor = min(2 * (max(orders) - min(orders)) + 20, levels[-1] + 1)
        last = None
        for digits in levels:
            with localcontext() as ctx:
                ctx.prec = digits
                ctx.Emax, ctx.Emin = 5000, -5000
                ctx.clear_flags()
                result = compute(spec.expr, values)
                if ctx.flags[Underflow]:
                    return None
                # Equal rounded zeros can hide a nonzero cancellation residual.
                suspect = ctx.flags[Inexact] and contains_zero(result)
                if (
                    not suspect
                    and digits >= floor
                    and last is not None
                    and stable(result, last)
                ):
                    out = as_number(result, exact=spec.relation == "==")
                    return out, digits
                last = result
    except (ArithmeticError, ValueError, TypeError, AttributeError, IndexError):
        return None
    return None


def as_number(v, *, exact=False):
    if type(v) is tuple:
        return [as_number(t, exact=exact) for t in v]
    if not v.is_finite() or v.adjusted() > 308:
        raise ValueError
    if v == v.to_integral_value() and (exact or abs(v) <= 2**53):
        return int(v)
    n = float(v)
    if not math.isfinite(n) or (n == 0 and v) or (exact and Decimal(n) != v):
        raise ValueError
    return n
