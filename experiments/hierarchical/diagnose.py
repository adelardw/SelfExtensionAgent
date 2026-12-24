"""Post-hoc localization only. Never pass an oracle or hidden verdict to Swarm."""

import asyncio
import json

from .report import BASE, FIRST, read, report, require, run


async def diagnose():
    records = []
    for cohort, block in report().items():
        cases = FIRST if cohort == "trial" else run.CASES
        for row in block["rows"]:
            if not row["stats"]["done"] or row["stats"]["hidden"]:
                continue
            slug, model, arm = row["job"]
            case = cases[slug]
            files = read(BASE / cohort / f"{slug}-{model}-{arm}.json")["answer"]
            restored = []
            for key, source in case["oracle"].items():
                result = await run.grade(case, {**files, key: source})
                require(result["exit_code"] >= 0, "unavailable")
                if result["ok"]:
                    restored.append(key)
            records.append(
                {
                    "block": cohort,
                    "job": row["job"],
                    "single_oracle_substitutions_restoring_hidden_pass": restored,
                }
            )
    return records


if __name__ == "__main__":
    print(json.dumps(asyncio.run(diagnose()), indent=2))
