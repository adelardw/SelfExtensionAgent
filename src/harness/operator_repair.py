"""Shortlist one-token operator changes. Only the existing host may test them."""

import ast
import io
import tokenize

# Try strictness before direction. Skip chained comparisons and while loops.
# The host sandbox remains mandatory for every candidate.
SWAPS = {
    "<": ("<=", ">", ">="),
    ">": (">=", "<", "<="),
    "<=": ("<", ">=", ">"),
    ">=": (">", "<=", "<"),
    "==": ("!=",),
    "!=": ("==",),
}


def neighbors(text):
    """Only modify an expression inside a single top-level function."""
    if len(text.encode()) > 5000 or not text.isascii():
        return ()
    try:
        tree = ast.parse(text)
        if sum(isinstance(n, ast.FunctionDef) for n in tree.body) != 1:
            return ()
        if any(
            isinstance(
                n,
                (
                    ast.While,
                    ast.Try,
                    ast.With,
                    ast.Raise,
                    ast.Global,
                    ast.Nonlocal,
                    ast.Yield,
                    ast.YieldFrom,
                ),
            )
            for n in ast.walk(tree)
        ):
            return ()
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
        if (
            fn.decorator_list
            or len([n for n in ast.walk(fn) if isinstance(n, ast.FunctionDef)]) != 1
        ):
            return ()
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
        lines = text.splitlines(keepends=True)
        variants = []
        for stmt in fn.body:
            for node in ast.walk(stmt):
                if not isinstance(node, ast.Compare) or len(node.ops) != 1:
                    continue
                a, b = node.left, node.comparators[0]
                if a.end_lineno != b.lineno:
                    continue
                for token in tokens:
                    if (
                        token.type != tokenize.OP
                        or token.string not in SWAPS
                        or token.start < (a.end_lineno, a.end_col_offset)
                        or token.end > (b.lineno, b.col_offset)
                    ):
                        continue
                    i = sum(map(len, lines[: token.start[0] - 1])) + token.start[1]
                    if text[i : i + len(token.string)] != token.string:
                        return ()
                    variants.append(
                        [
                            text[:i] + op + text[i + len(token.string) :]
                            for op in SWAPS[token.string]
                        ]
                    )
                    if len(variants) > 3:
                        return ()
        return tuple(v[k] for k in range(3) for v in variants if k < len(v))[:3]
    except (ValueError, SyntaxError, RecursionError, tokenize.TokenError):
        return ()


async def unique_repair(recovery, source):
    """Use a local candidate only if it uniquely survives this small neighborhood.

    Screen against an existing structured panel without altering the ledger,
    then send the survivor through the ordinary candidate and live checks.
    """
    from src.security.integrity import require_integrity

    from .action_policy import Room
    from .recovery_cost import Quote
    from .repair_ledger import measurement

    s = recovery.s
    check = s.checks[0]
    ledger = recovery.feedback.ledger
    row = ledger.rows.get(source, {}).get(check)
    if (
        not row
        or not row.cases
        or len(row.failed) < 2
        or check in ledger.unstable
        or not row.compatible(ledger.baseline[check])
        or s.o.control.version()
    ):
        return None
    options = neighbors(source)
    if not options:
        return None
    survivor = None
    for i, proposal in enumerate(options):
        if (
            not s.current()
            or s.o.control.pending
            or Room.read(s.o).seconds < 20
            or recovery.select("local", {"local": 0.5}, {"local": Quote(0, 0, 8, 0)})
            != "local"
        ):
            return None
        require_integrity()
        result = await s.o.control.call(
            lambda proposal=proposal: s.o.ws.preview_candidate(check, s.path, proposal)
        )
        obs = measurement(result)
        if not s.current() or s.o.control.pending or not obs or not row.compatible(obs):
            s.record("operator-search", tested=i + 1, status="incomparable")
            return None
        if not obs.failed:
            if survivor is not None:
                s.record("operator-search", tested=i + 1, status="ambiguous")
                return None
            survivor = proposal
    s.record(
        "operator-search", tested=len(options), status="unique" if survivor else "none"
    )
    return survivor
