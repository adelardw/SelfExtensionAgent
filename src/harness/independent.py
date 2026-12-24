"""Compile explicit public laws before seeing candidates. No eval or inferred vetoes."""

import ast
import itertools
import operator
import re

from src.security.sensitive import guard_text

from .representation_check import _example, _identifier

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def _integer(node, env):
    if isinstance(node, ast.Name) and node.id in env:
        value = env[node.id]
    elif isinstance(node, ast.Constant) and type(node.value) is int:
        value = node.value
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = -_integer(node.operand, env)
    elif isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        value = _OPS[type(node.op)](_integer(node.left, env), _integer(node.right, env))
    else:
        raise ValueError
    if value.bit_length() > 48:
        raise ValueError
    return value


def _reference(name, lines, examples):
    matches = [
        m
        for line in lines
        if (
            m := re.fullmatch(
                rf"For all integers? ([A-Za-z, ]+), {name}\(([A-Za-z, ]+)\) = ([A-Za-z0-9 +*/%()-]+)",
                line,
            )
        )
    ]
    if len(matches) != 1:
        return
    variables, params, expr = matches[0].groups()
    keys = [k.strip() for k in params.split(",")]
    if (
        len(keys) not in (1, 2)
        or len(set(keys)) != len(keys)
        or not all(_identifier(k) for k in keys)
        or keys != [k.strip() for k in variables.split(",")]
        or len(expr) > 160
    ):
        return
    try:
        tree = ast.parse(expr.strip(), mode="eval").body
        if sum(1 for _ in ast.walk(tree)) > 40:
            return

        def reference(args):
            return _integer(tree, dict(zip(keys, args, strict=True)))

        # A conflicting public witness means the contract is ambiguous.
        seen = set()
        for args, _, suffix, op, expected in examples:
            values = tuple(ast.literal_eval(a) for a in args)
            if (
                suffix
                or op != "=="
                or any(type(v) is not int for v in values)
                or reference(values) != ast.literal_eval(expected)
            ):
                return
            seen.add(values)
        cases = [
            (args, reference(args))
            for args in itertools.product((0, 1, -1, 2, -3, 11), repeat=len(keys))
            if args not in seen
        ]
    except (ValueError, SyntaxError, ArithmeticError, RecursionError, TypeError):
        return
    if cases:
        return (
            f"for _args, _expected in {cases!r}:\n"
            "    if _subject(*_args) != _expected:\n"
            "        raise AssertionError('integer equation')\n"
        )


def laws(path, task, rows):
    if (
        not isinstance(task, str)
        or len(task) > 16000
        or not path.endswith(".py")
        or not _identifier(path[:-3])
    ):
        return {}
    name = path[:-3]
    lines = [line.strip().removesuffix(".") for line in task.splitlines()]
    examples = [e for row in rows[:16] if (e := _example(row, name, name))]
    checks = {}
    code = _reference(name, lines, examples)
    if code:
        checks["integer equation"] = code
    pure = f"{name} must not mutate its inputs" in lines or bool(
        re.search(r"(?:^|[.!]\s+|\n)(?:Never|Do not) mutate inputs(?:[.!]|$)", task)
    )
    # Require an affirmative clause. Never infer a property from a sample.
    for args, seq, suffix, op, expected in examples:
        if any(a.startswith("iter(") for a in args):
            continue
        if pure and any(a.startswith(("[", "{")) for a in args):
            checks.setdefault(
                "input preservation",
                (
                    f"_args = [{', '.join(args)}]\n_before = repr(_args)\n"
                    "_subject(*_args)\nif repr(_args) != _before:\n"
                    "    raise AssertionError('input changed')\n"
                ),
            )
        if (
            len(args) != 1
            or 0 not in seq
            or f"{name} is permutation invariant" not in lines
        ):
            continue
        values = ast.literal_eval(args[0])
        variants = [v for v in (values[::-1], values[1:] + values[:1]) if v != values]
        if variants:
            checks.setdefault(
                "permutation invariance",
                "".join(
                    f"if not (_subject({v!r}){suffix} {op} {expected}):\n"
                    "    raise AssertionError('order changed result')\n"
                    for v in variants
                ),
            )
    out = {}
    for kind, body in checks.items():
        code = f"from {name} import {name} as _subject\n" + body
        if len(code.encode()) <= 4096:
            guard_text(code)
            out[code] = kind
    return out
