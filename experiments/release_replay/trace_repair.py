"""Try one local repair at the first public exception mismatch in each arm."""
import ast
import asyncio
import json
import re
from unittest.mock import patch

from . import adaptive, checks, run, score
from .paired_trace import TRACE


def correction(body, test, location, observed, issue, imports):
    match = re.fullmatch(r"T([1-9]\d*)E([1-9]\d*)", location)
    if not match:
        return
    line, example = map(int, match.groups())
    try:
        tree = ast.parse(test)
        guards = [n for n in ast.walk(tree) if isinstance(n, ast.With)
                  and len(n.items) == len(n.body) == 1 and n.body[0].lineno == example]
        if len(guards) != 1:
            return
        ctx = guards[0].items[0].context_expr
        if not (isinstance(ctx, ast.Call) and ast.unparse(ctx.func) in ("raises", "pytest.raises")
                and len(ctx.args) == 1 and not ctx.keywords):
            return
        target = ast.unparse(ctx.args[0])
        if not re.fullmatch(r"(?:[A-Za-z]\w*\.)?[A-Z]\w*", target):
            return
        if not re.search(r"(?<![\w.])" + re.escape(target) + r"(?!\w)", issue):
            return
        names = {a.asname or a.name.split(".")[0] for n in ast.parse(imports).body
                 if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        if target.split(".")[0] not in names and target not in (
            "ValueError", "TypeError", "IndexError", "KeyError", "RuntimeError"
        ):
            return
        raises = [n for n in ast.walk(ast.parse(body)) if isinstance(n, ast.Raise)
                  and n.lineno == line and n.exc is not None]
        if len(raises) != 1:
            return
        site = raises[0].exc
        if isinstance(site, ast.Call):
            site = site.func
        if not isinstance(site, (ast.Name, ast.Attribute)) or site.lineno != site.end_lineno:
            return
        if ast.unparse(site).split(".")[-1] != observed or observed == target.split(".")[-1]:
            return
        lines = body.encode().splitlines(keepends=True)
        i = site.lineno - 1
        lines[i] = lines[i][:site.col_offset] + target.encode() + lines[i][site.end_col_offset:]
        return b"".join(lines).decode()
    except (SyntaxError, ValueError, RecursionError):
        return


async def replay(root):
    results = []
    for path in sorted((adaptive.ROOT / "c").glob("*-body-*.json")):
        d = score.read(path)
        if d["arm"] == "prefix":
            continue
        c = run.CASES[d["task"]]
        row = dict(case=path.stem, attempted=False)
        results.append(row)
        for x in d["calls"][:-1]:
            body = x["body"]
            if not body or not x["bad"] or "ProcessFailure" in x["bad"].values() or checks.problem(c, body):
                continue
            if "raise" not in body or not any("raises(" in c.public[int(i)] for i in x["bad"]):
                continue
            with patch.object(checks, "DRIVER", TRACE):
                trace = await checks.grade(root, c, body)
            if set(trace) != set(x["bad"]) or "ProcessFailure" in trace.values():
                row.setdefault("unreproduced", []).append(x["actor"])
                continue
            for i, err in x["bad"].items():
                loc = trace[i].translate(str.maketrans("abcdefghij","0123456789"))
                new = correction(body, c.public[int(i)], loc, err, c.issue, c.imports)
                if new and score.normalize(c, new) == new and not checks.problem(c, new):
                    row.update(attempted=True, actor=x["actor"], location=loc,
                               public=await checks.grade(root, c, new))
                    if not row["public"]:
                        row["final"] = await checks.grade(root, c, new, hidden=True)
                    print(row)
                    break
            if row["attempted"]:
                break
    (run.HERE/"trace_repair.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    with checks.runtime() as root, patch.object(checks, "DRIVER", adaptive.DRIVER):
        asyncio.run(replay(root))
