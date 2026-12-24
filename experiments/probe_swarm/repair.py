"""Exploratory ABI repair on archived public candidates. No extra inference."""

import asyncio

from src.harness.contracts import paired_input
from src.harness.probes import compile_laws, probe

from .next.run import MODELS, ROOT, projects
from .run import (
    ARMS,
    CASES,
    CHECKS,
    contract,
    engine,
    fingerprint,
    grade,
    read,
)
from .run import (
    ROOT as PRIMARY,
)


async def evaluate(folder, cases, expressions):
    results = []
    previous = read(folder / "paired_input.json") if expressions else []
    for case in cases:
        laws = compile_laws(contract(case)["goal"])
        if not any(law.kind == "transform_batch" for law in laws):
            continue
        for m in MODELS:
            r = read(folder / m / (case + ".selection.json"))
            for arm in ARMS:
                a = r["arms"][arm]
                if a["pick"]:
                    continue
                checks = set(a["checks"])
                for digest in a["checks"]:
                    if len(checks) >= CHECKS:
                        break
                    s = paired_input(
                        r["artifacts"][digest], laws, expressions=expressions
                    )
                    if not s or fingerprint(s) in checks:
                        continue
                    checks.update(
                        fingerprint(z["candidate"])
                        for z in previous
                        if z["arm"] == arm and z["case"] == case and z["model"] == m
                    )
                    if len(checks) >= CHECKS or fingerprint(s) in checks:
                        continue
                    checks.add(fingerprint(s))
                    row = {
                        "model": m,
                        "case": case,
                        "arm": arm,
                        "base": digest,
                        "candidate": s,
                        "checks": len(checks),
                    }
                    results.append(row)
                    row["public"] = (await grade(case, s))["ok"]
                    if row["public"]:
                        receipt = await probe(s, laws)
                        if receipt and not receipt.failed:
                            row["pick"] = True
                            break
    for row in results:
        if row.get("pick"):
            verdict = await grade(row["case"], row["candidate"], False)
            row.update(ok=verdict["ok"], metrics=verdict.get("metrics"))
            print(row["case"], row["model"], row["arm"], row["ok"], row["metrics"])
    print("extra checks", len(results))
    engine.freeze(
        folder / ("paired_input_expr.json" if expressions else "paired_input.json"),
        results,
    )


async def main():
    for expressions in (False, True):
        await evaluate(PRIMARY, CASES, expressions)
        with projects.fixtures():
            await evaluate(ROOT, projects.CASES, expressions)


if __name__ == "__main__":
    asyncio.run(main())
