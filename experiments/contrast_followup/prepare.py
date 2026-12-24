"""Reconstruct the first executable failure of each remaining archived model-bank."""

import asyncio
import json
from pathlib import Path

from experiments.contrast_admission.inputs import E, d
from experiments.contrast_repair.dataset import (
    check,
    encode,
    g,
    prospective,
    replication,
    score,
)

HERE = Path(__file__).resolve().parent


def cases():
    out = {}
    for name, load in [
        ("", g.cases),
        ("replication", replication.fresh),
        ("prospective", prospective.cohort),
    ]:
        for k, r in load().items():
            if k in out:
                raise ValueError("colliding task")
            out[k] = r
    return out


async def prepare():
    score.require_integrity()
    tasks = cases()
    exclude = set(json.loads((d.HERE / "public.json").read_bytes())) | set(
        json.loads((E / "public.json").read_bytes())
    )
    sem = asyncio.Semaphore(3)

    async def work(part, k, assignment):
        async with sem:
            task = tasks[k]
            fn = task["entry_point"]
            x, h = g.split(task)
            st, truth = await score.execute(
                task["prompt"] + task["canonical_solution"], fn, x
            )
            if (
                st != "ok"
                or not truth
                or not h
                or set(map(repr, x)) & set(map(repr, h))
            ):
                raise ValueError(k)
            tests = list(zip(x, truth, strict=True))
            seeds = {}
            passed = {}
            for m, i in assignment.items():
                source = json.loads((part / "bank" / f"{k}-{m}-{i}.json").read_bytes())[
                    "source"
                ]
                status, passed[m] = await check(k, fn, source, tests)
                if status != "checked" or all(passed[m]):
                    raise ValueError(k)
                seeds[m] = source
            return k, {
                "fn": fn,
                "prompt": task["prompt"],
                "tests": encode(tests),
                "seeds": seeds,
                "passed": passed,
                "held": len(h),
                "roles": assignment,
            }

    jobs = []
    for name in ("", "replication", "prospective"):
        path = g.HERE / name
        for k, row in json.loads((path / "grades.json").read_bytes()).items():
            if k in exclude or not row.get("banks"):
                continue
            picks = {}
            for m, bank in row["banks"].items():
                for i in range(3):
                    if (
                        bank["status"][i][0] == "ok"
                        and bank["classes"][i] != bank["classes"][-1]
                    ):
                        picks[m] = i
                        break
            if picks:
                jobs.append(work(path, k, picks))
    data = dict(await asyncio.gather(*jobs))
    if len(data) != 53 or sum(len(v["roles"]) for v in data.values()) != 67:
        raise ValueError("unexpected sample size")
    file = HERE / "public.json"
    if file.exists():
        if data != json.loads(file.read_bytes()):
            raise ValueError("drift")
    else:
        g.write(file, data)
    print("prepared", len(data))


if __name__ == "__main__":
    asyncio.run(prepare())
