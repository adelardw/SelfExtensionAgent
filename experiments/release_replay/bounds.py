"""One local proposal per unsolved branch, before the final paid slot."""

import ast
import asyncio
import copy
import json
from pathlib import Path
from unittest.mock import patch

from . import adaptive, checks, run, score


def literal(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) in (int, float)
    ):
        return -node.operand.value
    return None


def limits(body, public):
    """Only alter a repeated literal guard immediately governing a raise."""
    if not body or len(body) > 4096:
        return
    try:
        tree = ast.parse(body)
    except (SyntaxError, ValueError, RecursionError):
        return
    values = []
    for example in public:
        for node in ast.walk(ast.parse(example)):
            if not isinstance(node, ast.With):
                continue
            if not any(
                isinstance(i.context_expr, ast.Call)
                and isinstance(i.context_expr.func, ast.Name)
                and i.context_expr.func.id == "raises"
                for i in node.items
            ):
                continue
            for call in ast.walk(node):
                if (
                    not isinstance(call, ast.Call)
                    or not isinstance(call.func, ast.Name)
                    or call.func.id != "f"
                ):
                    continue
                for arg in call.args:
                    for part in (
                        arg.elts if isinstance(arg, (ast.Tuple, ast.List)) else [arg]
                    ):
                        value = literal(part)
                        if value is not None and value not in values:
                            values.append(value)
    for guard in ast.walk(tree):
        if not isinstance(guard, ast.If) or not isinstance(guard.body[0], ast.Raise):
            continue
        tests = [
            n
            for n in ast.walk(guard.test)
            if isinstance(n, ast.Compare)
            and len(n.ops) == 1
            and isinstance(n.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE))
            and literal(n.comparators[0]) is not None
        ]
        if (
            not tests
            or len({(type(n.ops[0]), literal(n.comparators[0])) for n in tests}) != 1
        ):
            continue
        for threshold in values:
            if threshold == literal(tests[0].comparators[0]):
                continue
            updated = copy.deepcopy(tree)
            targets = {(n.lineno, n.col_offset) for n in tests}
            for n in ast.walk(updated):
                if isinstance(n, ast.Compare) and (n.lineno, n.col_offset) in targets:
                    n.comparators[0] = ast.Constant(threshold)
            yield ast.unparse(updated)


async def main(root):
    rows = []
    for p in sorted((adaptive.ROOT / "c").glob("*-*.json")):
        record = score.read(p)
        calls = record["calls"]
        if len(calls) != 4 or record["arm"] == "prefix":
            continue
        c = run.CASES[record["task"]]
        ranked = sorted(calls[:3], key=lambda x: len(x["bad"]))
        options = (
            (x, code)
            for x in ranked
            if "ProcessFailure" not in x["bad"].values()
            for code in limits(x["body"], c.public)
        )
        pick = next(
            (
                (x, code)
                for x, code in options
                if all(adaptive.key(code) != adaptive.key(y["body"]) for y in ranked)
            ),
            None,
        )
        if not pick:
            continue
        parent, code = pick
        body = score.normalize(c, code)
        failed = await checks.grade(root, c, body, debug=True)
        row = {
            "case": p.stem,
            "parent": parent["actor"],
            "public": failed,
            "code": body,
            "saved_tokens": calls[-1]["tokens"] if not failed else 0,
        }
        rows.append(row)
    for row in rows:
        c = run.CASES[row["case"].split("-")[1]]
        if not row["public"]:
            row["final"] = await checks.grade(root, c, row["code"], hidden=True)
        print({k: v for k, v in row.items() if k != "code"})
    (Path(__file__).parent / "branch" / "bounds.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )


if __name__ == "__main__":
    with checks.runtime() as root, patch.object(checks, "DRIVER", adaptive.DRIVER):
        asyncio.run(main(root))
