"""Small executable contracts for standalone Python tasks. No candidate code runs here."""

from __future__ import annotations

import ast
import re

from .probes import Law

_ID = r"[A-Za-z][A-Za-z0-9_]{0,54}"
_HEADER = re.compile(rf"def ({_ID})\(({_ID}(?:, *{_ID}){{0,3}})\)(.*)")
_BOUND = re.compile(rf"(positive|nonnegative) ({_ID}(?: or {_ID}){{0,3}})")


def numeric_laws(task):
    """Match one explicit universal range rule, with no unknown argument domains."""
    headers = {}
    requirements = []
    for line in task[:16000].splitlines():
        if len(line) > 512:
            continue
        line = line.strip()
        header = _HEADER.fullmatch(line)
        if header:
            name, params, rest = header.groups()
            args = tuple(p.strip() for p in params.split(","))
            if name in headers or len(set(args)) != len(args):
                return ()
            headers[name] = args, rest
        for sentence in re.split(r"(?<=\.)\s+", line):
            if sentence.startswith("Require ") and "ValueError" in sentence:
                requirements.append(sentence)
    if len(requirements) != 1 or not 1 <= len(headers) <= 6:
        return ()
    rule = re.fullmatch(
        r"Require (.+), raising ValueError on violations\.?", requirements[0]
    )
    if not rule:
        return ()
    bounds = {}
    for clause in rule[1].split(" and "):
        part = _BOUND.fullmatch(clause)
        if not part:
            return ()
        for key in part[2].split(" or "):
            if key in bounds:
                return ()
            bounds[key] = int(part[1] == "positive")
    laws = []
    for name, (args, rest) in headers.items():
        if not set(args) <= bounds.keys():
            continue
        # A disjunction between parameters of the *same* function is ambiguous.
        if any(
            len(set(c.split()[1::2]) & set(args)) > 1 for c in rule[1].split(" and ")
        ):
            continue
        cases = []
        for i, key in enumerate(args):
            for bad in range(-1, bounds[key]):
                values = [1] * len(args)
                values[i] = bad
                cases.append((key, bounds[key], values))
        laws.append(Law("bounds", (name,), tuple(cases)))
        call = re.search(rf"\. Call ({_ID})\.?$", rest)
        if call and call[1] in headers and call[1] != name:
            laws.append(Law("calls", (name, call[1]), ([2] * len(args),)))
    return tuple(laws)


def add_guards(source, laws, failed):
    """Propose guards only for failed, explicit bounds. The host rechecks the proposal."""
    missing = {l.names[0]: l for l in laws if l.kind == "bounds" and l.label in failed}
    if not missing:
        return None
    try:
        tree = ast.parse(source)
        changed = False
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef) or fn.name not in missing:
                continue
            args = fn.args
            bounds = {k: n for k, n, _ in missing[fn.name].inputs}
            if (
                fn.decorator_list
                or args.posonlyargs
                or args.defaults
                or args.vararg
                or args.kwonlyargs
                or args.kwarg
                or [a.arg for a in args.args] != list(bounds)
                or "ValueError" in bounds
            ):
                continue
            at = int(ast.get_docstring(fn) is not None)
            test = " or ".join(
                f"{key} <= 0" if n else f"{key} < 0" for key, n in bounds.items()
            )
            fn.body[at:at] = ast.parse(f"if {test}: raise ValueError").body
            changed = True
        if changed:
            text = ast.unparse(tree) + "\n"
            compile(text, "<guard-proposal>", "exec")
            if len(text.encode()) <= 16000:
                return text
    except (SyntaxError, TypeError, RecursionError, ValueError):
        pass
    return None


def feedback(law, data):
    """Keep actual counterexamples small, but preserve their expected semantics."""
    if law.kind == "bounds":
        return f"{law.names[0]}{tuple(data[2])} must raise ValueError ({data[0]} must be {'positive' if data[1] else 'nonnegative'})."
    if law.kind == "calls":
        return f"{law.names[0]}{tuple(data)} must call {law.names[1]}."
    if law.kind == "transform_batch":
        return "Fit on X only. Follow the declared return shape. Each Z row must match processing that row alone."
    if law.kind == "predict_batch":
        return "Predict one label per test row. Predictions must be unchanged if other test rows are removed."
    if law.kind in ("smallest", "first"):
        return f"Identical training rows: return the {law.kind} original label for each query, not a class index."
    return ""


def matrix_hint(laws):
    """Keep the two partition roles visible before the first implementation."""
    kinds = [law.kind for law in laws]
    if kinds.count("transform_batch") != 1 or kinds.count("predict_batch") != 1:
        return ""
    return (
        "\nFor the paired matrix contract, fit only on training X (n,d). "
        "Preserve the declared output. For a pair return training then test matrices. "
        "In prediction, use the same fitted transformation on training and test rows. "
        "Pair transformed training rows with y. Return original labels for transformed test rows. "
        "Follow the stated tie and interpolation rules."
    )


def _zero_guard(target, value, env):
    """Recognize local scale[scale == 0] = 1 without allowing arbitrary stores."""
    return (
        isinstance(target, ast.Subscript)
        and isinstance(target.value, ast.Name)
        and target.value.id in env
        and isinstance(target.slice, ast.Compare)
        and isinstance(target.slice.left, ast.Name)
        and target.slice.left.id == target.value.id
        and len(target.slice.ops) == 1
        and isinstance(target.slice.ops[0], ast.Eq)
        and isinstance(target.slice.comparators[0], ast.Constant)
        and target.slice.comparators[0].value == 0
        and isinstance(value, ast.Constant)
        and value.value == 1
    )


def paired_transform(source, laws, failed, *, task=""):
    """Repair a common fit/transform mixup by reusing the draft's expression.

    Straight-line assignments, optional zero guards and a two-component return.
    Never synthesize estimator logic. Both proposals need full verification.
    """
    from copy import deepcopy

    fits = [
        law.names[0]
        for law in laws
        if law.kind == "transform_batch" and law.label in failed
    ]
    consumers = [law.names[0] for law in laws if law.kind == "predict_batch"]
    if len(fits) != 1 or len(source.encode()) > 16000:
        return ()
    try:
        tree = ast.parse(source)
        funcs = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
        if len(funcs) != sum(isinstance(f, ast.FunctionDef) for f in tree.body):
            return ()

        def simple(f, arity):
            a = f.args
            return (
                not (
                    f.decorator_list
                    or a.defaults
                    or a.posonlyargs
                    or a.kwonlyargs
                    or a.kwarg
                    or a.vararg
                )
                and len(a.args) == arity
            )

        f = funcs[fits[0]]
        if not simple(f, 2):
            return ()
        train, test = (arg.arg for arg in f.args.args)
        last = f.body[-1]
        if not (
            isinstance(last, ast.Return)
            and isinstance(last.value, ast.Tuple)
            and len(last.value.elts) == 2
        ):
            return ()
        env = {}
        for stmt in f.body[:-1]:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)) or (
                isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
            ):
                continue
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                return ()
            lhs = stmt.targets[0]
            if _zero_guard(lhs, stmt.value, env):
                continue
            args = lhs.elts if isinstance(lhs, ast.Tuple) else [lhs]
            for a in args:
                if not isinstance(a, ast.Name) or a.id in env or a.id in (train, test):
                    return ()
                env[a.id] = stmt.value
        expr = last.value.elts[0]
        if isinstance(expr, ast.Name):
            expr = env.get(expr.id, expr)
        if not isinstance(expr, ast.BinOp):
            return ()

        def names(node):
            return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}

        if train not in names(expr) or test in names(expr):
            return ()

        def replace_input(expr, old, new):
            for node in ast.walk(expr):
                if (
                    isinstance(node, ast.Name)
                    and node.id == old
                    and isinstance(node.ctx, ast.Load)
                ):
                    node.id = new

        for v in env.values():
            if test in names(v):
                if (
                    not isinstance(v, ast.Call)
                    or not v.args
                    or not isinstance(v.args[0], ast.Name)
                    or v.args[0].id != test
                ):
                    return ()
                replace_input(v, test, train)
            if (
                isinstance(v, ast.Call)
                and isinstance(v.func, ast.Attribute)
                and v.func.attr in {"percentile", "quantile"}
                and isinstance(v.func.value, ast.Name)
                and v.func.value.id in {"np", "numpy"}
                and re.search(r"\blinear interpolation\b", task, re.IGNORECASE)
            ):
                for kw in v.keywords:
                    if kw.arg in ("method", "interpolation") and isinstance(
                        kw.value, ast.Constant
                    ):
                        kw.value = ast.Constant("linear")
        # Do not duplicate calls or copy an expression with side effects.
        if any(
            isinstance(
                n,
                (
                    ast.Call,
                    ast.NamedExpr,
                    ast.Await,
                    ast.Yield,
                    ast.Lambda,
                    ast.comprehension,
                ),
            )
            for n in ast.walk(expr)
        ):
            return ()
        if ast.get_docstring(f) is not None:
            f.body.pop(0)
        other = deepcopy(expr)
        replace_input(other, train, test)
        last.value.elts[1] = other
        results = [ast.unparse(tree)]
        if len(consumers) == 1 and consumers[0] in funcs:
            g = funcs[consumers[0]]
            if simple(g, 3):
                x, _, z = (arg.arg for arg in g.args.args)
                # Reuse transformed training data for all downstream operations.
                aliases = []
                for stmt in g.body:
                    if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                        continue
                    v = stmt.value
                    if not (
                        isinstance(v, ast.Call)
                        and isinstance(v.func, ast.Name)
                        and v.func.id == f.name
                    ):
                        continue
                    target = stmt.targets[0]
                    if not (
                        isinstance(target, ast.Tuple)
                        and len(target.elts) == 2
                        and all(isinstance(n, ast.Name) for n in target.elts)
                        and target.elts[1].id == "_"
                        and not v.keywords
                        and len(v.args) == 2
                        and all(isinstance(n, ast.Name) for n in v.args)
                        and v.args[1].id in (x, v.args[0].id)
                        and v.args[0].id in (x, z)
                    ):
                        aliases.clear()
                        break
                    aliases.append((stmt, target.elts[0], v.args[0]))
                if (
                    len(aliases) == 2
                    and {a.id for _, _, a in aliases} == {x, z}
                    and sum(
                        isinstance(n, ast.Name) and n.id == f.name for n in ast.walk(g)
                    )
                    == 2
                ):
                    for stmt, target, arg in aliases:
                        stmt.targets = [target]
                        stmt.value = arg
                    if ast.get_docstring(g) is not None:
                        g.body.pop(0)
                    g.body[0:0] = ast.parse(f"{x},{z}={f.name}({x},{z})").body
                    results.insert(0, ast.unparse(tree))
        return tuple(
            v
            for v in dict.fromkeys(results)
            if v != source and len(v.encode()) <= 16000
        )
    except (SyntaxError, ValueError, RecursionError, TypeError, KeyError):
        return ()
