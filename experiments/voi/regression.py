"""Post-hoc sensitivity only. Never expose the hidden grader to challenge()."""

import asyncio
import json
from types import SimpleNamespace as NS

from experiments.hierarchical.report import BASE, FIRST, read, report, run
from src.harness.representation_runtime import challenge, plan
from src.runtime import hitl


async def call(op):
    return await op()


async def replay():
    hitl.set_work_mode("auto")
    control = NS(version=lambda: 0, pending=False, deadline_at=None, call=call)
    rows = []
    for cohort, block in report().items():
        for row in block["rows"]:
            if not row["stats"]["done"]:
                continue
            slug, m, arm = row["job"]
            case = (FIRST if cohort == "trial" else run.CASES)[slug]
            files = read(BASE / cohort / f"{slug}-{m}-{arm}.json")["answer"]
            examples = {
                k: dict(enumerate(tests)) for k, tests in case["modules"].items()
            }
            steps = {k: {"outputs": [k + ".py"]} for k in examples}
            s = NS(
                o=NS(
                    control=control,
                    ws=NS(public_case_examples=examples),
                    harness=NS(config={}),
                ),
                hierarchy=NS(graph=NS(plan=steps)),
                verification=True,
                rep_left=32,
                record=lambda *a, **kw: None,
            )
            s.representations = plan(s, case["task"])
            results = {
                k: await challenge(s, k, k + ".py", files[k], "live") for k in examples
            }
            hidden = await run.grade(case, files)
            if hidden["exit_code"] < 0:
                raise RuntimeError("Independent grading unavailable")
            rows.append(
                {
                    "cohort": cohort,
                    "job": row["job"],
                    "hidden": hidden["ok"],
                    "outcomes": results,
                    "challenges": 32 - s.rep_left,
                    "dispute": False in results.values(),
                }
            )
    return rows


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), indent=2))
