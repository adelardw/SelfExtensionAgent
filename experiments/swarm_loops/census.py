"""Post-selection oracle audit. No model calls, no return path to the controller."""

import asyncio
import json

from experiments.component_search.hidden import TESTS
from src.harness.loops import LoopSwarm, extract, render
from src.security.integrity import inspect

from .private import EXTRA
from .run import ROOT, SUITE, check, digest, freeze

FOLDER = ROOT / "census"


def enumerate_rows(case, task):
    rows = {}
    portfolios = {}
    for arm in ("pool", "selective", "broadcast", "solo"):
        session = json.loads((ROOT / "selection" / f"{case}-{arm}.json").read_bytes())
        engine = LoopSwarm(task.tests, None, None)
        for e, name in zip(
            (e for e in session["events"] if e["kind"] == "ask"),
            session["used"],
            strict=True,
        ):
            raw = json.loads((ROOT / "calls" / (name + ".json")).read_bytes())["source"]
            units = extract(raw, e["actor"], e["targets"], task.tests)
            if {k: v.key for k, v in units.items()} != e["units"]:
                raise ValueError("Wrong producer")
            engine.add(units)
        groups = [(arm, engine.candidates()), (arm + "-whole", engine.originals)]
        for label, group in groups:
            ids = []
            for row in group:
                if set(row) != set(task.tests):
                    continue
                text = render(row, task.tests)
                sha = digest(text.encode())
                rows[sha] = text
                ids.append(sha)
            portfolios[label] = sorted(set(ids))
    return rows, portfolios


async def main():
    if inspect()["status"] != "verified" or not (ROOT / "scores.json").exists():
        raise ValueError("Requires a completed campaign and intact harness")
    FOLDER.mkdir(exist_ok=True)
    limit = asyncio.Semaphore(3)
    for case, task in SUITE.items():
        rows, pools = enumerate_rows(case, task)

        async def grade(key, text, case=case, task=task):
            async with limit:
                public = await check(task, None, text)
                strict = public and await check(
                    task, None, text, {**EXTRA, **TESTS}[case]
                )
                if type(public) is not bool or type(strict) is not bool:
                    raise RuntimeError("Indeterminate score")
                return key, [int(public), int(strict)]

        grades = dict(await asyncio.gather(*(grade(k, v) for k, v in rows.items())))
        freeze(FOLDER / (case + ".json"), {"pools": pools, "grades": grades})
        print(
            case,
            len(rows),
            [
                (k, sum(grades[h][1] for h in pools[k]))
                for k in ("pool-whole", "pool", "selective", "broadcast", "solo-whole")
            ],
            flush=True,
        )


if __name__ == "__main__":
    asyncio.run(main())
