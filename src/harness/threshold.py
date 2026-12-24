"""One literal-only repair proposal from an explicit negative API example."""

import ast
import math
import re
import textwrap

from .evidence_flow import exception_laws


def number(node):
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant) and type(node.value) in (float, int)


def propose(region, source, task, excerpts=""):
    if not (task or excerpts) or len(source.encode()) > 4096 or not region.path.endswith(".py"):
        return None
    try:
        fn = ast.parse(region.prefix + region.indent + "pass").body[0]
        if not isinstance(fn, ast.FunctionDef):
            return None
        names = [a.arg for a in fn.args.posonlyargs + fn.args.args]
        # Only read explicit single-line calls, never execute a test excerpt.
        pattern = rf"(?m)^[ \t]*with (?:pytest\.)?raises\((\w+)\):[ \t]*\n[ \t]+({fn.name}\([^\n]{{1,512}}\))[ \t]*$"
        text = task + "\n" + excerpts[:4096]
        for error, call in re.findall(pattern, text):
            task += f"\n{call} raises {error}."
        laws = exception_laws(task)
        if not laws:
            laws = exception_laws(f"def {fn.name}({', '.join(names)})\n" + task)
        examples = [
            law.inputs[0]
            for law in laws
            if law.names == (fn.name,) and law.kind == "invariant_raises"
        ]
        if not examples:
            return None
        tree = ast.parse(textwrap.dedent(source))
        lines = source.encode().splitlines(keepends=True)
        proposals = set()
        for guard in tree.body:
            if not isinstance(guard, ast.If) or not isinstance(
                guard.body[0], ast.Raise
            ):
                continue
            err = guard.body[0].exc
            if isinstance(err, ast.Call):
                err = err.func
            if not isinstance(err, ast.Name):
                continue
            terms = (
                guard.test.values
                if isinstance(guard.test, ast.BoolOp)
                and isinstance(guard.test.op, ast.Or)
                else [guard.test]
            )
            sites = []
            for term in terms:
                if (
                    isinstance(term, ast.Call)
                    and isinstance(term.func, ast.Attribute)
                    and term.func.attr == "any"
                    and not term.args
                    and not term.keywords
                ):
                    term = term.func.value
                if not (
                    isinstance(term, ast.Compare)
                    and len(term.ops) == 1
                    and isinstance(term.ops[0], (ast.LtE, ast.GtE))
                    and isinstance(term.left, ast.Name)
                    and term.left.id in names
                    and number(term.comparators[0])
                ):
                    break
                sites.append(term)
            if len(sites) != len(terms):
                continue
            keys = {(type(t.ops[0]), ast.literal_eval(t.comparators[0])) for t in sites}
            if len(keys) != 1:
                continue
            _, old = keys.pop()
            values = set()
            for exc, args in examples:
                if exc != err.id:
                    continue
                for t in sites:
                    i = names.index(t.left.id)
                    if i >= len(args):
                        continue
                    v = args[i]
                    if v[0] in ("list", "tuple") and len(v[1]) == 1:
                        v = v[1][0]
                    if v[0] != "atom":
                        continue
                    v = v[1]
                    if type(v) in (int, float) and math.isfinite(v) and v != old:
                        values.add(v)
            if len(values) != 1:
                continue
            value = values.pop()
            updated = lines.copy()
            for term in reversed(sites):
                literal = term.comparators[0]
                if literal.lineno != literal.end_lineno:
                    return None
                i = literal.lineno - 1
                offset = len(region.indent.encode())
                line = updated[i]
                if not line.startswith(region.indent.encode()):
                    return None
                if ast.get_source_segment(textwrap.dedent(source), literal) != line[
                    offset + literal.col_offset : offset + literal.end_col_offset
                ].decode():
                    return None
                updated[i] = (
                    line[: offset + literal.col_offset]
                    + repr(value).encode()
                    + line[offset + literal.end_col_offset :]
                )
            proposals.add(b"".join(updated).decode())
        if len(proposals) == 1:
            candidate = proposals.pop()
            region.validate({"path": region.path, "old": region.old, "new": candidate})
            return candidate
    except (
        ValueError,
        SyntaxError,
        RecursionError,
        OverflowError,
        IndexError,
        TypeError,
    ):
        return None
    return None
