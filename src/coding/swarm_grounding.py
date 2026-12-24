"""Small, deterministic repairs over explicit source references. Always preview before adoption."""

import ast
import re
from pathlib import PurePosixPath

from .swarm_evidence import _IDENT, _RULE, lean_binders


def exports(path, text, task, draft):
    """Recognize top-level Python definitions even if a bounded read ended mid-function."""
    parts = PurePosixPath(path).with_suffix("").parts
    if not parts or not all(p.isidentifier() for p in parts) or len(text) > 160000:
        return {}
    wanted = set(re.findall(r"\b[A-Za-z]\w*\b", task + "\n" + draft))
    names = re.findall(
        r"^(?:(?:async )?def|class) ([A-Za-z]\w*)\s*[(\:]", text, re.MULTILINE
    )
    return {n: ".".join(parts) for n in names if n in wanted and len(n) <= 80}


def move_import(source, message, symbols, target):
    """Propose moving one explicitly failed binding to a unique sibling module."""
    missing = re.search(
        r"ImportError: cannot import name '(\w+)' from '([\w.]+)'", message
    )
    if not missing:
        return
    name, old = missing.groups()
    package = ".".join(PurePosixPath(target).parent.parts)
    module = symbols.get(name)
    if (
        not package
        or not module
        or old == module
        or module.rpartition(".")[0] != package
        or old.rpartition(".")[0] != package
    ):
        return
    try:
        tree = ast.parse(source)
        imports = [
            n
            for n in tree.body
            if isinstance(n, ast.ImportFrom)
            and n.module
            and n.level < 2
            and (package + "." if n.level else "") + n.module == old
            and any(a.name == name for a in n.names)
        ]
        if len(imports) != 1:
            return
        stmt = imports[0]
        if stmt.col_offset or stmt.end_lineno != stmt.lineno:
            return
        lines = source.splitlines(keepends=True)
        if lines[stmt.lineno - 1].strip() != ast.get_source_segment(source, stmt):
            return
        keep = [a for a in stmt.names if a.name != name]
        take = [a for a in stmt.names if a.name == name]
        destination = module.split(".")[-1] if stmt.level else module
        chunk = [ast.ImportFrom(stmt.module, keep, stmt.level)] if keep else []
        chunk.append(ast.ImportFrom(destination, take, stmt.level))
        lines[stmt.lineno - 1] = "\n".join(ast.unparse(n) for n in chunk) + "\n"
        return "".join(lines)
    except (ValueError, SyntaxError, RecursionError, UnicodeError):
        return


def proof_plans(declarations, goal, limit=4):
    """Bounded term search. Interpolate only names, simple literals and fixed tactics."""
    header = goal.rsplit("theorem ", 1)[-1].split(":= by", 1)[0].strip()
    match = re.match(_IDENT + r"\s+", header)
    parsed = lean_binders(header[match.end() :]) if match else None
    if not parsed or limit <= 0 or len(header) > 4000:
        return
    local, conclusion = parsed
    if not all(re.fullmatch(_IDENT, n) for n in local):
        return
    rules = []
    constructors = []
    for row in re.split(r"\n(?=\S)", declarations):
        rule = _RULE.match(row)
        if rule:
            decl = lean_binders(row[rule.end() :])
            if decl and 0 < len(decl[0]) <= 8:
                rules.append((rule[1], *decl))
        ind = re.match(r"inductive (" + _IDENT + r")\b", row)
        if ind:
            for name, ty in re.findall(
                r"(?m)^\s*\|\s+(" + _IDENT + r")\b[^:\n]*:\s*([^\n]*)", row
            ):
                arity = ty.count("→")
                if 1 <= arity <= 3:
                    constructors.append((ind[1] + "." + name, arity))

    def apply_terms():
        # Forward saturation. Match explicit applications present in the hypotheses,
        # solve a missing premise locally and let Lean close the resulting goal.
        for rule, args, result in rules:
            if "∧" not in result and "∃" not in result:
                continue
            terms = []
            for i, arg in enumerate(args):
                if arg in local:
                    terms.append(arg)
                elif (
                    i + 1 < len(args)
                    and args[i + 1] in local
                    and (
                        literal := re.search(
                            r"\b(true|false|[0-9]{1,6})\s+"
                            + re.escape(args[i + 1])
                            + r"\b",
                            header,
                        )
                    )
                ):
                    terms.append(literal[1])
                else:
                    terms.append("(by grind)")
            if terms.count("(by grind)") <= 1:
                yield f"  have := {rule} {' '.join(terms)}\n  grind\n"

        # Backward chaining. A transition constructor produces the first premise
        # of a rule, a previously available bound discharges its last premise.
        head = re.match(_IDENT + r"\b", conclusion)
        if not head:
            return
        for rule, args, result in rules:
            if not result.startswith(head[0] + " ") or not 2 <= len(args) <= 4:
                continue
            for ctor, arity in constructors:
                if not ctor.startswith(head[0] + ".") or arity > len(local):
                    continue
                operands = " ".join(local[-arity:])
                for helper, needed, bound in rules:
                    if (
                        helper == rule
                        or len(needed) != 1
                        or not re.search("[≤≥<>]", bound)
                        or "↔" in bound
                    ):
                        continue
                    premise = (
                        needed[0]
                        if needed[0] in local and needed[0] != args[0]
                        else local[-1]
                    )
                    fragments = [
                        f"({ctor} {operands})",
                        *(["_"] * (len(args) - 2)),
                        f"({helper} {premise})",
                    ]
                    yield f"  exact {rule} {' '.join(fragments)}\n"

    for i, plan in enumerate(apply_terms()):
        if i >= limit:
            break
        yield plan


def focused_reference(path, observation, task):
    """Prioritize one named interface over boilerplate within the original read budget."""
    header, sep, body = observation.partition("\n")
    if not sep or not header.startswith("FILE ") or len(observation) > 160000:
        return observation
    wanted = exports(path, body, task, "")
    if not wanted:
        return observation
    lines = body.splitlines()
    for pos, line in enumerate(lines):
        match = re.match(r"^(?:(?:async )?def|class) ([A-Za-z]\w*)\s*[(\:]", line)
        if not match or match[1] not in wanted:
            continue
        name = match[1]
        section = []
        for current in lines[pos : pos + 22]:
            if section and current and not current[0].isspace():
                break
            section.append(current)
        return (
            f"{header} [excerpt from line {pos + 1}, {wanted[name]}.{name}]\n"
            + "\n".join(section).rstrip()
            + "\n[use read for remaining lines]"
        )
    return observation


def retain_first(source):
    """Propose one lossless group materialization after a consuming peek.

    Require an itertools.groupby loop, exactly two uses of the group variable,
    and two consecutive statements. Keep the original calls and comments.
    """
    if len(source.encode()) > 16000 or "groupby" not in source or "next" not in source:
        return
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return
    names = {
        a.asname or a.name
        for n in tree.body
        if isinstance(n, ast.ImportFrom) and not n.level and n.module == "itertools"
        for a in n.names
        if a.name == "groupby"
    }
    if not names or "_sw_first" in source:
        return

    def arg(call, name):
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == name
            and not call.keywords
            and len(call.args) == 1
        ):
            return call.args[0]
        return None

    for loop in ast.walk(tree):
        if (
            not isinstance(loop, ast.For)
            or not isinstance(loop.iter, ast.Call)
            or not isinstance(loop.iter.func, ast.Name)
            or loop.iter.func.id not in names
            or not isinstance(loop.target, ast.Tuple)
            or len(loop.target.elts) != 2
            or not isinstance(loop.target.elts[1], ast.Name)
            or loop.orelse
        ):
            continue
        group = loop.target.elts[1].id
        if (
            sum(
                isinstance(n, ast.Name) and n.id == group
                for stmt in loop.body
                for n in ast.walk(stmt)
            )
            != 2
        ):
            continue
        for stmt, later in zip(loop.body, loop.body[1:], strict=False):
            if (
                not isinstance(stmt, ast.Assign)
                or not isinstance(later, (ast.Expr, ast.Assign))
                or any(
                    isinstance(
                        n, (ast.Lambda, ast.IfExp, ast.BoolOp, ast.comprehension)
                    )
                    for s in (stmt, later)
                    for n in ast.walk(s)
                )
            ):
                continue
            peeks, drains = [], []
            for n in ast.walk(stmt.value):
                value = arg(n, "next")
                value = arg(value, "iter") or value
                if isinstance(value, ast.Name) and value.id == group:
                    peeks.append(n)
            for n in ast.walk(later.value):
                value = arg(n, "list")
                if isinstance(value, ast.Name) and value.id == group:
                    drains.append(n)
            if (
                len(peeks) != 1
                or len(drains) != 1
                or peeks[0].lineno >= drains[0].lineno
            ):
                continue
            peek, drain = peeks[0], drains[0]
            lines = source.encode().splitlines(keepends=True)
            for expr, replacement in (
                (peek, "(_sw_first := " + ast.unparse(peek) + ")"),
                (drain, "[_sw_first, *" + group + "]"),
            ):
                if expr.lineno != expr.end_lineno:
                    return
                i = expr.lineno - 1
                lines[i] = (
                    lines[i][: expr.col_offset]
                    + replacement.encode()
                    + lines[i][expr.end_col_offset :]
                )
            return b"".join(lines).decode()
