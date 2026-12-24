"""Re-run independent grading in clean rooms, separately from model inference."""

import asyncio
import json
from types import SimpleNamespace as NS

from src.harness.integration_contract import contracts, missing_helpers
from src.runtime import hitl

from .report import HERE, base, read, require
from .tasks import CASES


async def recheck():
    hitl.set_work_mode("auto")
    rows = []
    for cohort in ("trial", "repeat", "final", "fork", "final/fork", "receipts/fork"):
        root = HERE / cohort
        for score in read(root / "scores.json"):
            task, m, arm = score["job"]
            case = CASES[task]
            data = read(root / f"{task}-{m}-{arm}.json")
            require(base.fingerprint(data) == score["receipt"], score["job"])
            hidden = await base.grade(case, data["answer"])
            require(
                hidden["exit_code"] >= 0 and hidden["ok"] == score["hidden"],
                score["job"],
            )
            cfg = base.config(case, base.MODELS[m], arm)
            ctx = NS(
                o=NS(harness=NS(config=cfg)),
                verification=True,
                hierarchy=NS(graph=NS(plan=cfg["swarm_steps"])),
            )
            required = contracts(ctx, case["task"])
            disputes = {
                name: list(unused)
                for name, (_, modules) in required.items()
                if (unused := missing_helpers(data["answer"].get(name, ""), modules))
            }
            rows.append(
                {
                    "cohort": cohort,
                    "job": score["job"],
                    "hidden": hidden["ok"],
                    "done": data["status"] == "done",
                    "unreferenced": disputes,
                }
            )
    return rows


if __name__ == "__main__":
    print(json.dumps(asyncio.run(recheck()), indent=2))
