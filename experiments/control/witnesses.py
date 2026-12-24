"""Post-hoc diagnostics. Never imported by the task, harness or grading driver."""

import asyncio
import json

from src.runtime import hitl

from .report import demand, outcome, read
from .run import CASES, HERE, base

TESTS = {
    "ranking": """from choosecut import choosecut
rows = [(2,1)]*3 + [(2,0)] + [(1,1)] + [(1,0)]*2 + [(0,1)] + [(0,0)]*3
assert choosecut(rows) == 2
""",
    "calendar": """from merge import merge
assert merge([(1,1)]) == []
""",
}


async def main():
    hitl.set_work_mode("auto")
    rows = []
    for cohort in ("trial", "repeat"):
        root = HERE / cohort
        for score in read(root / "scores.json"):
            task, model, arm = score["job"]
            data = read(root / f"{task}-{model}-{arm}.json")
            demand(base.fingerprint(data) == score["receipt"], score["job"])
            if data["status"] != "done":
                continue
            probe = {**CASES[task], "hidden": TESTS[task]}
            demand(await outcome(probe, probe["oracle"]), task)
            rows.append(
                {
                    "cohort": cohort,
                    "job": score["job"],
                    "hidden": score["hidden"],
                    "witness_pass": await outcome(probe, data["answer"]),
                }
            )
    print(json.dumps(rows, indent=2, sort_keys=True))


if __name__ == "__main__":
    asyncio.run(main())
