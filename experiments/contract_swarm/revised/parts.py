"""Diagnostic replay. The first public assertion is checked independently of integration."""

import ast
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from src.harness.contracts import discover, graft, normalize

from ..audit import archived
from ..projects import ML, PUBLIC, fixtures, suite
from ..run import CASES, MODELS, PROOFS, ROOT, engine, fingerprint, grade, read


async def prefix(case, text):
    with fixtures(case), TemporaryDirectory() as d:
        path = Path(d).resolve()
        p = suite.build(path, case)
        if suite.evaluate.validate(p, text):
            return False
        (path / p.target).write_text(text)
        script = (
            ("import numpy as np\nfrom predictor import transform\n" + PUBLIC[case])
            if case in ML
            else suite.SWE[case][3]
        )
        line = next(
            node.end_lineno
            for node in ast.parse(script).body
            if isinstance(node, ast.Assert)
        )
        result = await suite.evaluate.execute(
            p, path, suite.HEADER + "\n".join(script.splitlines()[:line]) + "\n"
        )
        return result["ok"]


async def trial(m, c, task, preserve):
    arm = read(ROOT / m / (c + ".selection.json"))["arms"]["contracts"]
    replies = [read(ROOT / m / (k + ".json"))["source"] for k in arm["used"]]
    # One branch per named function, with an explicit public assertion for the first.
    seed, units = discover("", task["goal"])
    # Preserve the module import environment of the original owner.
    try:
        tree = ast.parse(replies[0] if preserve else "")
        imports = [
            ast.unparse(n)
            for n in tree.body
            if isinstance(n, (ast.Import, ast.ImportFrom))
        ]
        seed = "\n".join([*imports, seed])
    except SyntaxError:
        pass
    n = 0
    choice = None
    certified = None
    owner = None
    tested = set()
    trials = []
    for i, reply in enumerate(replies):
        if not reply:
            continue
        row = [normalize(reply, u) for u in units]
        x = graft(seed, row[0], units[0].name)
        if certified is None and x and n < 9 and x not in tested:
            tested.add(x)
            n += 1
            if await prefix(c, x):
                certified = x
                owner = i
        if row[1]:
            trials.append((i, row[1]))
    donor = None
    if certified:
        for i, code in trials:
            text = graft(certified, code, units[1].name)
            if not text or text in tested or n >= 10:
                continue
            tested.add(text)
            n += 1
            if (await grade(c, text))["ok"]:
                choice = text
                donor = i
                break
    return {
        "case": c,
        "model": m,
        "checks": n,
        "slots": len(replies),
        "first": owner,
        "second": donor,
        "digest": fingerprint(choice) if choice else None,
        "ok": bool(choice and (await grade(c, choice, False))["ok"]),
    }


async def run(preserve):
    tasks = archived()
    rows = [
        await trial(m, c, tasks[c], preserve)
        for m in MODELS
        for c in CASES
        if c not in PROOFS
    ]
    engine.freeze(
        ROOT / "revised" / ("parts_imports.json" if preserve else "parts.json"), rows
    )
    print([(r["model"], r["case"], r["first"], r["second"], r["ok"]) for r in rows])


if __name__ == "__main__":
    for preserve in (False, True):
        asyncio.run(run(preserve))
