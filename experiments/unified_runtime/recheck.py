"""Verify historical assignments and independently regrade archived artifacts, offline."""

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

from experiments.collective_runtime.audit import undo

from . import projects, trial
from .modules import evaluate

run = trial.run
HERE = Path(__file__).parent


def verify_assignment():
    run.require_integrity()
    previous = undo(run.source_hashes(), "unified_runtime/modules")
    with patch.object(run, "source_hashes", return_value=previous):
        spec = trial.frozen()
        if projects.manifest() != run.load(projects.OUT / "manifest.json"):
            raise ValueError("project assignment drift")
    return spec


async def projects_report(folder, runner):
    saved = run.load(folder / "report.json")

    def compare(path, data):
        if path != folder / "report.json" or saved != data:
            raise ValueError("project grade drift")

    with patch.object(run, "save", compare):
        await runner("report")


async def algorithms():
    spec = verify_assignment()
    previous = run.load(HERE / "report.json")
    for auto in (0, 1):
        chosen = dict(
            spec,
            settings=spec["settings"][2 * auto : 2 * auto + 2],
            jobs=[j for j in spec["jobs"] if j[0] == auto],
        )
        rerun = await trial.score.score(chosen, trial.OUTPUT)
        for row in rerun["rows"]:
            job = [auto, row["case"], run.MODELS.index(row["model"]), row["arm"]]
            metrics = trial.OUTPUT / run.path(job).with_suffix(".metrics").name
            row["auto_checks"] = sum(
                e["reason"] == "automatic" for e in run.load(metrics)["checks"]
            )
        if rerun != previous[str(auto)]:
            raise ValueError("algorithm grade drift")
    return previous


async def sensitivity(report):
    """Post hoc domain audit, never used in routing or in the primary trial score."""
    dataset, record = run.cases()["Mbpp_597"]

    def valid(args):
        a, b, k = args
        return sorted(a) == a and sorted(b) == b and 1 <= k <= len(a) + len(b)

    trimmed = dict(record)
    for field in ("base_input", "plus_input"):
        trimmed[field] = [args for args in record[field] if valid(args)]
    case = run.make_case(dataset, trimmed)
    outcomes = []
    for group in report.values():
        for row in group["rows"]:
            if row["case"] != "Mbpp_597":
                continue
            raw = next(
                run.load(p)
                for p in trial.OUTPUT.glob("*-Mbpp_597-*.json")
                if run.fingerprint(run.load(p)) == row["hash"]
            )
            filtered = await run.grade(case, raw["answer"], True)
            outcomes.append(
                {"job": raw["job"], "raw": row["hidden"], "filtered": filtered["ok"]}
            )
    return {
        "case": "Mbpp_597",
        "inputs": {
            k: [len(record[k]), len(trimmed[k])] for k in ("plus_input", "base_input")
        },
        "post_hoc": True,
        "rows": outcomes,
    }


async def main():
    report = await algorithms()
    result = await sensitivity(report)
    print(json.dumps(result, indent=2))
    output = HERE / "sensitivity.json"
    if output.exists():
        if run.load(output) != result:
            raise ValueError("sensitivity drift")
    else:
        run.save(output, result)
    previous = undo(run.source_hashes(), "unified_runtime/modules")
    old_manifest = run.load(projects.OUT / "manifest.json")
    if old_manifest["runtime"] != run.fingerprint(previous):
        raise ValueError("old inventory")
    # Already validated the complete historical manifest. Only replay archived answers.
    with patch.object(projects, "manifest", return_value=old_manifest):
        await projects_report(projects.OUT, projects.main)
    second = undo(run.source_hashes(), "unified_runtime/contracts")
    with patch.object(run, "source_hashes", return_value=second):
        await projects_report(evaluate.OUT, evaluate.run)
    print("All recorded outcomes reproduced.")


if __name__ == "__main__":
    asyncio.run(main())
