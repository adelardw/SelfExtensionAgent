"""One optional worker action for finite, pure Python iterator contracts."""

import ast

from .recovery import fingerprint
from .transfer import CATALOG


def buffered_candidate(turn, source, *, max_items):
    """Propose a bounded second draft. Return None to use the normal worker.

    The host must authorize buffering of the first parameter and recheck
    this candidate in its isolated verifier. Limit counts references, not bytes.
    """
    if (
        getattr(turn.memory, "rule", "") != CATALOG["reread"][1]
        or not turn.memory.avoid
        or type(max_items) is not int
        or not 1 <= max_items <= 65536
        or not isinstance(source, str)
        or len(source.encode()) > 16000
        or dict(turn.context).get(turn.target) != fingerprint(source)
    ):
        return None
    try:
        tree = ast.parse(source)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            return None
        fn = tree.body[0]
        args = fn.args.posonlyargs + fn.args.args
        if not args or fn.decorator_list:
            return None
        param = args[0].arg
        # A local import avoids using a candidate's own list/tuple bindings.
        alias = "_swarm_islice"
        if alias in source or any(
            isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(fn)
        ):
            return None
        prefix = ast.parse(f"""
from itertools import islice as {alias}
{param} = [*{alias}({param}, {max_items + 1})]
if {param}[{max_items}:]:
    raise ValueError('iterator exceeds authorized limit')
""").body
        pos = 1 if ast.get_docstring(fn) is not None else 0
        fn.body[pos:pos] = prefix
        candidate = ast.unparse(tree)
        return candidate if len(candidate.encode()) <= 16000 else None
    except (SyntaxError, ValueError, RecursionError):
        return None
