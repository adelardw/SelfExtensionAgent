"""Offline one-component substitutions. The harness never sees oracles or scores."""

import asyncio
import json

from src.runtime import hitl

from . import transfer
from .report import demand, outcome, read
from .run import CASES, HERE, base


async def diagnose():
    hitl.set_work_mode("auto")
    rows = []
    for cohort, cases in (
        ("trial", CASES),
        ("repeat", CASES),
        ("transfer", transfer.CASES),
    ):
        root = HERE / cohort
        for score in read(root / "scores.json"):
            task, model, arm = score["job"]
            case = cases[task]
            data = read(root / f"{task}-{model}-{arm}.json")
            demand(base.fingerprint(data) == score["receipt"], score["job"])
            if score["hidden"]:
                continue
            answer = data["answer"]
            restores = []
            sufficient = []
            for key, reference in case["oracle"].items():
                if await outcome(case, {**answer, key: reference}):
                    restores.append(key)
                if not await outcome(
                    case, {**case["oracle"], key: answer.get(key, "")}
                ):
                    sufficient.append(key)
            rows.append(
                {
                    "cohort": cohort,
                    "job": score["job"],
                    "done": data["status"] == "done",
                    "single_replacement_restores": restores,
                    "alone_breaks_reference": sufficient,
                }
            )
    print(json.dumps(rows, indent=2, sort_keys=True))


if __name__ == "__main__":
    asyncio.run(diagnose())
