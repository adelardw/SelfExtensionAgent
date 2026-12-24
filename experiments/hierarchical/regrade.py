"""Re-run the hidden gates on saved artifacts, never contact a model."""

import asyncio

from .report import BASE, FIRST, read, report, require, run


async def verify():
    counts = {}
    for cohort, block in report().items():
        cases = FIRST if cohort == "trial" else run.CASES
        block_total = 0
        for row in block["rows"]:
            slug, model, arm = row["job"]
            artifact = read(BASE / cohort / f"{slug}-{model}-{arm}.json")["answer"]
            grade = await run.grade(cases[slug], artifact)
            require(
                grade["exit_code"] >= 0 and grade["ok"] == row["stats"]["hidden"],
                row["job"],
            )
            block_total += int(grade["ok"])
        counts[cohort] = block_total
    return counts


if __name__ == "__main__":
    print(asyncio.run(verify()))
