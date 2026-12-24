"""Re-run isolated final graders against recorded submissions, never call a model."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.diverse_followup import run as follow

from .report import d, load, report, require


async def replay():
    repair = d.r.repair
    rows = load(d.DATA / "scores.json")["rows"]
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        repair.copy_deps(root)
        for row in rows:
            path = repair.path_for(row["case"], row["model"], row["arm"])
            run = load(path)
            require(d.r.field.core.fingerprint(run) == row["hash"], path.name)
            graded = await repair.grade(d.CASES[row["case"]], run["answer"], root, True)
            require(graded["ok"] == row["artifact"], path.name)
    print(f"{d.DATA.parent.name} matched {len(rows)} saved grades")


async def main():
    report()
    with d.study():
        await replay()
    with follow.inputs(), d.study():
        await replay()


if __name__ == "__main__":
    asyncio.run(main())
