"""Exploratory checks on frozen outputs. Never used during selection."""

import ast
import asyncio
from unittest.mock import patch

from ..run import ROOT, base, fixtures, run

# Executed only by the existing isolated SWE grader.
EDGE = """
for fn in (pages,spans,locate):
    for args in ((-1,1),(1,0),(1,-1)):
        try:fn(*args)
        except ValueError:pass
        else:raise AssertionError
"""
CALL = """
from unittest.mock import patch
with patch('httpx.pagination.pages', wraps=pages) as witness:
    assert spans(5,2)==[(0,2),(2,4),(4,5)]
    assert witness.called
"""


def transfer(source):
    """Test a fixed post-hoc hypothesis. Never infer a new requirement from peers."""
    module = ast.parse(source)
    funcs = {f.name: f for f in module.body if isinstance(f, ast.FunctionDef)}
    if not {"pages", "spans", "locate"} <= funcs.keys():
        return None
    pattern = ast.dump(ast.parse("count < 0 or size <= 0", mode="eval").body)
    for name in ("pages", "spans"):
        if not any(
            isinstance(n, ast.If)
            and ast.dump(n.test) == pattern
            and isinstance(n.body[0], ast.Raise)
            for n in funcs[name].body
        ):
            return None
    dest = funcs["locate"]
    if any(isinstance(n, ast.If) for n in dest.body):
        return None
    dest.body[:0] = ast.parse("if offset < 0 or size <= 0: raise ValueError").body
    return ast.unparse(module)


async def check(src):
    case = "httpx"
    original = base.SWE[case]
    row = {}
    for key, extra in (("public", ""), ("bounds", EDGE), ("call", CALL)):
        with patch.dict(
            base.SWE, {case: (*original[:3], original[3] + extra, original[4])}
        ):
            row[key] = (await base.grade(case, src, True))["ok"]
    row["original_grade"] = (await base.grade(case, src, False))["ok"]
    return row


async def main():
    rows = []
    with fixtures():
        for model in run.MODELS:
            data = run.read(ROOT / model / "httpx.selection.json")
            for arm, result in data["arms"].items():
                if not result["pick"]:
                    continue
                src = data["artifacts"][result["pick"]]
                row = {"model": model, "arm": arm, "before": await check(src)}
                candidate = transfer(src)
                if candidate:
                    row["posthoc"] = await check(candidate)
                print(row)
                rows.append(row)
    run.engine.freeze(ROOT / "audit/boundaries.json", rows)


if __name__ == "__main__":
    asyncio.run(main())
