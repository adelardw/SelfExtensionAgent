"""Post hoc diagnostics of reference disagreement. Never adjust trial scores."""

import asyncio
import json

from . import run as r


def median_domain(a, b, n):
    return n == len(a) == len(b) and n > 0 and a == sorted(a) and b == sorted(b)


async def main():
    records, jobs = r.design()
    scores = json.loads((r.DATA / "scores.json").read_text())
    output = {}
    for k, i, _ in jobs:
        name = f"{k}-{i}"
        raw = json.loads((r.DATA / f"{name}.json").read_text())
        if r.digest(raw) != scores[name]["hash"]:
            raise ValueError(name)
        rows = raw["seeds"].copy()
        if raw["arms"]:
            rows.append(raw["options"][raw["arms"]["auto"]])
        first = next((z for z in rows if z["failed"] == []), None)
        if not first or scores[name][first["input"]]:
            continue
        record = records[k]
        bad = await r.tasks.grade(record, first["source"], True)
        if not bad:
            raise ValueError(name)
        inputs = r.tasks.inputs(record, True)
        detail = {"failed": len(bad), "first_input": inputs[bad[0]]}
        if record["entry_point"] == "get_median":
            valid = {j for j, x in enumerate(inputs) if median_domain(*x)}
            detail.update(
                valid_total=len(valid),
                total=len(inputs),
                failures_on_valid=len(valid.intersection(bad)),
            )
        output[name] = detail
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    asyncio.run(main())
