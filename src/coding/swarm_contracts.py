"""Static counterexample hints for Python proposals. Never execute a candidate here."""

import ast
import re
from itertools import pairwise

_HINTS = {
    "exception": "The contract names an exception, but no matching raise is visible. Check invalid inputs separately from empty inputs. Verify delegated validation, or raise the required type.",
    "consumed": "A parameter may be exhausted by an earlier loop. Trace a single-use iterator. Materialize once before validation or consume it once.",
    "shadowed": "An earlier exit subsumes a later comparison. Check equality and both strict orderings separately.",
    "state": "A rejected operation must not commit speculative progress. Try a failed request followed by a smaller valid one.",
}


def _bound(expr):
    if (
        isinstance(expr, ast.Compare)
        and len(expr.ops) == 1
        and isinstance(expr.left, ast.Name)
        and isinstance(expr.comparators[0], (ast.Name, ast.Constant))
    ):
        return expr.left.id, ast.dump(expr.comparators[0]), type(expr.ops[0])
    return None


def _shadowed(tree):
    # Direct siblings only. Forget facts across assignments and control flow.
    subsets = {ast.GtE: {ast.Gt, ast.Eq, ast.GtE}, ast.LtE: {ast.Lt, ast.Eq, ast.LtE}}
    for parent in ast.walk(tree):
        body = getattr(parent, "body", None)
        if not isinstance(body, list):
            continue
        for first, second in pairwise(body):
            if not (
                isinstance(first, ast.If)
                and isinstance(second, ast.If)
                and not first.orelse
                and len(first.body) == 1
                and isinstance(
                    first.body[0], (ast.Continue, ast.Return, ast.Raise, ast.Break)
                )
            ):
                continue
            a, b = _bound(first.test), _bound(second.test)
            if a and b and a[:2] == b[:2] and b[2] in subsets.get(a[2], ()):
                return True
    return False


def _consumed(fn):
    args = {x.arg for x in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)}
    exhausted = set()
    for stmt in fn.body:
        if (
            isinstance(stmt, ast.If)
            and not stmt.orelse
            and len(stmt.body) == 1
            and isinstance(stmt.body[0], (ast.Return, ast.Raise))
        ):
            continue
        if not isinstance(
            stmt, (ast.For, ast.Return, ast.Assign, ast.AnnAssign, ast.Expr)
        ):
            exhausted.clear()
            continue
        if exhausted and any(
            isinstance(n, ast.Name)
            and isinstance(n.ctx, ast.Load)
            and n.id in exhausted
            for n in ast.walk(stmt)
        ):
            return True
        if (
            isinstance(stmt, ast.For)
            and isinstance(stmt.iter, ast.Name)
            and stmt.iter.id in args
            and not any(isinstance(n, ast.Break) for n in ast.walk(stmt))
        ):
            exhausted.add(stmt.iter.id)
        for n in ast.walk(stmt):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                args.discard(n.id)
                exhausted.discard(n.id)
    return False


def _unchecked_exception(tree, query):
    """Match explicit exception contracts against raise sites, ignoring docs and comments.

    Delegated validation, aliases and subclasses may be correct. This is a review
    signal only. Never synthesize code or execute a user-provided test here.
    """
    required = set(
        re.findall(
            r"\b(?:raise[sd]?|throw[sn]?|reject\w*|выброс\w*|отклон\w*)\b"
            r"[^.!?\n]{0,80}?\b([a-z_]\w*error|exception)\b",
            query,
        )
    )
    if not required:
        return False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Raise):
            continue
        error = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
        if isinstance(error, (ast.Name, ast.Attribute)):
            required.discard(
                (error.id if isinstance(error, ast.Name) else error.attr).casefold()
            )
    return bool(required)


def contract_risks(tree, query):
    codes = []
    if _unchecked_exception(tree, query):
        codes.append("exception")
    if _shadowed(tree):
        codes.append("shadowed")
    if re.search(
        r"iterator|iterable|one.pass|single.pass|итератор|однопроход", query
    ) and any(_consumed(fn) for fn in tree.body if isinstance(fn, ast.FunctionDef)):
        codes.append("consumed")
    if re.search(
        r"without (?:consuming|advancing|changing|mutating)|rollback|без изменения",
        query,
    ) and _early_commit(tree):
        codes.append("state")
    return codes


def _early_commit(tree):
    """Flag mutation of carried state BEFORE a branch that ends a search."""

    def stores(node):
        return {
            n.id
            for n in ast.walk(node)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }

    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        carried = set()
        for outer in fn.body:
            if isinstance(outer, ast.For):
                for inner in outer.body:
                    if not isinstance(inner, (ast.For, ast.While)):
                        continue
                    for branch in inner.body:
                        if any(isinstance(n, ast.Break) for n in ast.walk(branch)):
                            break
                        if carried & stores(branch):
                            return True
            if isinstance(outer, (ast.Assign, ast.AnnAssign)):
                carried.update(stores(outer))
    return False


def warnings(codes):
    return [_HINTS[c] for c in codes if c in _HINTS]


def valid_codes(codes):
    return (
        isinstance(codes, list)
        and len(codes) <= len(_HINTS)
        and all(c in _HINTS for c in codes)
    )


def file_risks(path, task):
    if path.suffix != ".py" or path.stat().st_size > 128000:
        return []
    try:
        return contract_risks(ast.parse(path.read_text()), task.casefold())
    except (OSError, SyntaxError, ValueError, RecursionError):
        return []
