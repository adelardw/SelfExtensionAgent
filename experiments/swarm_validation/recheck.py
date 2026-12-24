"""Re-run the unchanged project oracles on every public-positive recovery in isolation."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import genes, projects
from .gene_audit import audit, load, require


async def replay():
    cells = audit()["by_state"]
    results = {}
    for case, model, arm in genes.jobs():
        path = genes.path(genes.ROOT, case, model, arm)
        row = load(path)
        if not row["public"]:
            continue
        key = row["final"]
        require(key in row["candidates"], "missing final artifact")
        with TemporaryDirectory() as d:
            check = await projects.graded(
                projects.CASES[case], row["candidates"][key], True, Path(d).resolve()
            )
        require(check["ok"] == cells[f"{model}-{case}"][arm]["verified"], path.name)
        # Keep the exception class only, never raw output or paths.
        status = "passed" if check["ok"] else "other"
        if not check["ok"]:
            last = check["output"].strip().splitlines()[-1:]
            if last:
                kind = last[0].partition(":")[0]
                if kind in {
                    "networkx.exception.NetworkXUnfeasible",
                    "AssertionError",
                    "IndexError",
                }:
                    status = kind
        results[path.name] = {"artifact": key, "status": status}
    return results


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), sort_keys=True, indent=2))
