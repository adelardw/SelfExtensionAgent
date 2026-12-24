"""Post-hoc localization. Never imported by the solver or the live driver."""

import asyncio
import json

from src.runtime import hitl

from .final import CASES, HERE, base
from .report import demand, read


async def checked(task, files):
    row = await base.grade(task, files)
    demand(row["exit_code"] >= 0, "evaluator")
    return row["ok"]


async def main():
    hitl.set_work_mode("auto")
    folder = HERE / "repeat"
    job = ["filters", 0, "chain"]
    d = read(folder / "filters-0-chain.json")
    score = next(row for row in read(folder / "scores.json") if row["job"] == job)
    demand(
        base.fingerprint(d) == score["receipt"]
        and not score["hidden"]
        and d["status"] == "done",
        job,
    )
    task = CASES["filters"]
    reference = task["oracle"]
    candidate = d["answer"]
    repairs = {}
    breaks = {}
    for k in reference:
        repairs[k] = await checked(task, {**candidate, k: reference[k]})
        breaks[k] = not await checked(task, {**reference, k: candidate[k]})
    contrast = {
        **task,
        "hidden": "from glue import glue\nassert glue([(0,1),(3,4)],1)==[(0,1),(3,4)]",
    }
    print(
        json.dumps(
            {
                "job": job,
                "repaired_by": repairs,
                "broken_by": breaks,
                "contrast_reference": await checked(contrast, reference),
                "contrast_candidate": await checked(contrast, candidate),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
