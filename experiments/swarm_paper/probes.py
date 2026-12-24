"""Exploratory isolation of existing SWE assertions. Runs only in the project sandbox."""

import ast
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.project_compare import evaluate

from .collect import write
from .projects import ROOT, SWE, build
from .provenance import records


def split_tests(case):
    """Split at assertions and enumerate loop inputs without changing predicates."""
    stmts = ast.parse(SWE[case][4]).body
    for i, stmt in enumerate(stmts):
        if isinstance(stmt, ast.ClassDef):
            continue
        if isinstance(stmt, ast.For):
            prefix = [s for s in stmts[:i] if isinstance(s, ast.ClassDef)]
            for j, entry in enumerate(stmt.iter.elts):
                one = ast.For(
                    target=stmt.target,
                    iter=ast.List(elts=[entry], ctx=ast.Load()),
                    body=stmt.body,
                    orelse=[],
                )
                code = ast.Module(body=prefix + [one], type_ignores=[])
                yield f"{i}.{j}", ast.unparse(ast.fix_missing_locations(code))
        else:
            assert isinstance(stmt, ast.Assert)
            if case == "requests" and i == 4:
                # The final state assertion without preceding calls is vacuous.
                continue
            yield str(i), ast.unparse(stmt)


async def probe():
    results = {}
    for row, _ in records():
        if row["cohort"] != "transfer" or row["domain"] != "swe" or not row["work"]:
            continue
        case = row["case"]
        name = f"{row['rep']}-{case}-{row['arm']}"
        source = json.loads((ROOT / "runs" / (name + ".json")).read_bytes())["source"]
        failures = []
        for label, script in split_tests(case):
            with TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                p = build(root, case)
                if evaluate.validate(p, source):
                    raise ValueError("Invalid public submission")
                (root / p.target).write_text(source)
                checks = (root / "public.py").read_text() + "\n" + script + "\n"
                verdict = await evaluate.execute(p, root, checks)
            if not verdict["ok"]:
                failures.append(label)
        if bool(failures) == bool(row["passed"]):
            raise ValueError("Probe outcomes differ from complete suite")
        results[name] = {"sha": row["sha"], "failed": failures}
    print(
        len(results),
        "artifacts",
        {k: v["failed"] for k, v in results.items() if v["failed"]},
    )
    tests = {case: dict(split_tests(case)) for case in SWE}
    write(
        ROOT / "probes.json",
        (
            json.dumps({"tests": tests, "results": results}, indent=2, sort_keys=True)
            + "\n"
        ).encode(),
    )


if __name__ == "__main__":
    asyncio.run(probe())
