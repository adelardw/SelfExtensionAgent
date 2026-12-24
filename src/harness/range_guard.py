"""Conservative numeric repair proposals. Never execute a candidate in the host."""

import ast
import textwrap

# Conversions here are for real-valued consumers only. Never widen counters
# used as indices, exact integer results, or modular arithmetic.
_REAL = {"sqrt", "log", "log2", "log10", "log1p", "cbrt"}
_REDUCE = {"sum", "prod", "dot"}
_INTS = {f"{prefix}int{bits}" for prefix in ("", "u") for bits in (8, 16, 32, 64)}


def _attr(node, alias, names):
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == alias
        and node.attr in names
    )


def _integer(node, alias, known):
    """Track local casts and simple integer-preserving transformations."""
    if isinstance(node, ast.Name):
        return node.id in known
    if isinstance(node, ast.Attribute):
        return node.attr in {"data", "T"} and _integer(node.value, alias, known)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            return (
                _integer(node.left, alias, known)
                and isinstance(node.right, ast.Constant)
                and type(node.right.value) is int
                and node.right.value >= 0
            )
        return (
            isinstance(node.op, (ast.Add, ast.Sub, ast.Mult))
            and _integer(node.left, alias, known)
            and (
                _integer(node.right, alias, known)
                or isinstance(node.right, ast.Constant)
                and type(node.right.value) is int
            )
        )
    if not isinstance(node, ast.Call):
        return False
    if _attr(node.func, alias, _INTS):
        return len(node.args) == 1 and not node.keywords
    if isinstance(node.func, ast.Attribute) and node.func.attr == "astype":
        return bool(node.args and _attr(node.args[0], alias, _INTS))
    if _attr(node.func, alias, {"array", "asarray", "zeros", "ones", "arange"}):
        dtype = next((k.value for k in node.keywords if k.arg == "dtype"), None)
        if dtype is not None:
            return _attr(dtype, alias, _INTS)
        return (
            node.func.attr in {"array", "asarray"}
            and len(node.args) == 1
            and not node.keywords
            and _integer(node.args[0], alias, known)
        )
    if _attr(node.func, alias, _REDUCE):
        return (
            not node.keywords
            and len(node.args) == (2 if node.func.attr == "dot" else 1)
            and all(_integer(v, alias, known) for v in node.args)
        )
    return (
        isinstance(node.func, ast.Attribute)
        and node.func.attr in {"sum", "prod", "ravel", "flatten", "reshape"}
        and all(k.arg == "axis" for k in node.keywords)
        and not node.args
        and _integer(node.func.value, alias, known)
    )


def _binds(node, alias):
    if isinstance(node, ast.Name):
        return node.id == alias and not isinstance(node.ctx, ast.Load)
    if isinstance(
        node,
        (
            ast.FunctionDef,
            ast.ClassDef,
            ast.AsyncFunctionDef,
            ast.ExceptHandler,
            ast.MatchAs,
            ast.MatchStar,
        ),
    ):
        return node.name == alias
    if isinstance(node, ast.alias):
        return (
            node.name != "numpy" and (node.asname or node.name.split(".")[0]) == alias
        ) or node.name == "*"
    return False


def widen_product(module, region, body):
    """Offer one local edit for a potentially wrapping product in a real function.

    This is a risk hypothesis, not a proof of runtime dtype or reachability.
    Only operate in a single non-shadowed NumPy namespace, on plain local names.
    """
    if (
        not region
        or not region.path.endswith(".py")
        or len(body.encode()) > 5000
        or len(module.encode()) > 64000
    ):
        return None
    try:
        tree = ast.parse(module)
        aliases = [
            item.asname or "numpy"
            for statement in tree.body
            if isinstance(statement, ast.Import)
            for item in statement.names
            if item.name == "numpy"
        ]
        if len(aliases) != 1:
            return None
        alias = aliases[0]
        code = textwrap.dedent(body)
        fn = ast.parse(region.prefix + body).body[0]
        block = ast.parse(code)
        if sum(1 for _ in ast.walk(block)) > 700:
            return None
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or any(
            isinstance(n, ast.arg) and n.arg == alias for n in ast.walk(fn)
        ):
            return None
        if any(
            isinstance(
                n,
                (
                    ast.Import,
                    ast.ImportFrom,
                    ast.FunctionDef,
                    ast.ClassDef,
                    ast.AsyncFunctionDef,
                    ast.Lambda,
                    ast.Global,
                    ast.Nonlocal,
                    ast.NamedExpr,
                    ast.comprehension,
                ),
            )
            or _binds(n, alias)
            for n in ast.walk(block)
        ):
            return None
        if any(
            _binds(n, alias)
            for stmt in tree.body
            if not isinstance(
                stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            )
            for n in ast.walk(stmt)
        ) or any(_binds(stmt, alias) for stmt in tree.body):
            return None
        known = set()
        counters = set()
        lengths = set()
        matches = []
        for stmt in block.body:
            if isinstance(stmt, (ast.Return, ast.Assign)):
                for call in ast.walk(stmt.value) if stmt.value else ():
                    if (
                        not isinstance(call, ast.Call)
                        or not _attr(call.func, alias, _REAL)
                        or len(call.args) != 1
                        or call.keywords
                    ):
                        continue
                    arg = call.args[0]
                    if (
                        isinstance(arg, ast.BinOp)
                        and isinstance(arg.op, ast.Mult)
                        and all(
                            isinstance(v, ast.Name) and v.id in counters
                            for v in (arg.left, arg.right)
                        )
                        and arg.lineno == arg.end_lineno
                    ):
                        matches.append(arg)
            assigned = (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            )
            integer = assigned and _integer(stmt.value, alias, known)
            scalar = False
            if assigned:
                value = stmt.value
                # A length correction is common for sums over distinct pairs.
                if (
                    isinstance(value, ast.BinOp)
                    and isinstance(value.op, (ast.Sub, ast.Add))
                    and isinstance(value.right, ast.Name)
                    and value.right.id in lengths
                ):
                    value = value.left
                    integer = _integer(value, alias, known)
                scalar = integer and (
                    isinstance(value, ast.Call)
                    and _attr(value.func, alias, _INTS | {"sum", "prod"})
                    or isinstance(value, ast.Name)
                    and value.id in counters
                )
            changed = {
                n.id
                for n in ast.walk(stmt)
                if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)
            }
            for group in (known, counters, lengths):
                group.difference_update(changed)
            if integer:
                known.add(stmt.targets[0].id)
                if scalar:
                    counters.add(stmt.targets[0].id)
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target = stmt.targets[0]
                if (
                    isinstance(target, ast.Tuple)
                    and len(target.elts) == 1
                    and isinstance(target.elts[0], ast.Name)
                    and isinstance(stmt.value, ast.Attribute)
                    and stmt.value.attr == "shape"
                ):
                    lengths.add(target.elts[0].id)
        if len(matches) != 1:
            return None
        arg = matches[0]
        lines = body.splitlines(keepends=True)
        i = arg.lineno - 1
        raw = lines[i].encode()
        offset = len(raw) - len(code.splitlines(keepends=True)[i].encode())
        a, b = offset + arg.left.col_offset, offset + arg.left.end_col_offset
        # A floating operand promotes scalar NumPy multiplication before it wraps.
        lines[i] = (
            raw[:a] + alias.encode() + b".float64(" + raw[a:b] + b")" + raw[b:]
        ).decode()
        variant = "".join(lines)
        region.validate({"path": region.path, "old": region.old, "new": variant})
        return variant
    except (ValueError, SyntaxError, RecursionError, IndexError):
        return None
