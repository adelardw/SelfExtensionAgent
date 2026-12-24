"""Diagnostic only: grade all file combinations after freezing replay proposals."""

import asyncio
from itertools import product
from pathlib import Path

from .replay import MODELS, proposals, run, source


async def main():
    report = []
    for name, case in source.CASES.items():
        for model in MODELS:
            choices = [source.draft(name), *proposals(name, model)]
            combinations = product(
                *(dict.fromkeys(q[path] for q in choices) for path in case.targets)
            )
            rows = []
            for combo in combinations:
                files = dict(zip(case.targets, combo, strict=True))
                public = await run.grade(case, files)
                full = await run.grade(case, files, True)
                rows.append(
                    {
                        "digest": run.core.fingerprint(files),
                        "public": public["ok"],
                        "full": full["ok"],
                        "timeout": public.get("timed_out", False)
                        or full.get("timed_out", False),
                    }
                )
            report.append({"case": name, "model": model, "combinations": rows})
            print(
                name,
                model,
                len(rows),
                sum(r["public"] for r in rows),
                sum(r["full"] for r in rows),
                flush=True,
            )
    run.core.freeze(Path(__file__).with_name("coverage.json"), report)


if __name__ == "__main__":
    asyncio.run(main())
