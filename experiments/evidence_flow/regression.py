"""Re-run only the added probes on the historical regression cohort."""

import asyncio
import json
from collections import Counter

from experiments.swarm_validation import genes, projects
from src.harness.evidence_flow import exception_laws
from src.harness.probes import probe

from .run import HERE, F, read


async def evaluate():
    rows = {}
    counts = Counter()
    for file, prior in read(genes.ROOT / "recheck.json").items():
        row = read(genes.ROOT / file)
        sha = prior["artifact"]
        source = row["candidates"][sha]
        if F(source) != sha or row["final"] != sha:
            raise ValueError("Historical artifact drift")
        laws = exception_laws(projects.CASES[row["case"]].goal())
        label = "no_rule"
        if laws:
            report = await probe(source, laws)
            if not report or report.inconclusive:
                label = "unavailable"
            else:
                label = "rejected" if report.failed else "passed"
        expected = "correct" if prior["status"] == "passed" else "incorrect"
        counts[expected + "_" + label] += 1
        rows[file] = {**prior, "probe": label}
    return {"entries": rows, "counts": dict(counts)}


if __name__ == "__main__":
    summary = asyncio.run(evaluate())
    path = HERE / "regression.json"
    if path.exists() and read(path) != summary:
        raise ValueError("Regression drift")
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(summary["counts"])
