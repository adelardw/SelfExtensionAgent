"""Exploratory paired ablation after the main study. Only the catalogue differs."""

import argparse
import asyncio
from unittest.mock import patch

from . import field, transfer

ROOT = field.BASE / "without_catalogue"
core = field.core
pilot = field.pilot
CASES = transfer.transfer_tasks.CASES
SHARDS = 10


def jobs():
    with patch.object(field, "CASES", CASES):
        return [job for job in field.jobs() if job[2] == "recursive"]


def manifest():
    previous = field.read(transfer.ROOT / "manifest.json")
    with (
        patch.object(field, "CASES", CASES),
        patch.object(field, "settings", transfer.settings),
    ):
        field.demand(
            core.fingerprint(transfer.manifest()) == core.fingerprint(previous),
            "version",
        )
    configs = {}
    for m in field.MODELS:
        expected = previous["settings"][m]["recursive"]
        cfg = field.settings("recursive", m)
        for k, v in transfer.CATALOG.items():
            field.demand(expected["orchestration"].pop(k) == v, "catalogue")
        field.demand(expected == cfg, "ablation mismatch")
        configs[m] = cfg
    return {
        "transfer": core.fingerprint(field.read(transfer.ROOT / "manifest.json")),
        "script": core.fingerprint((field.BASE / "ablation.py").read_text()),
        "settings": configs,
        "jobs": jobs(),
        "criterion": "Exploratory paired difference clustered by task. No pooling or retuning.",
    }


def compare():
    a = field.read(transfer.ROOT / "scores.json")["rows"]
    b = field.read(ROOT / "scores.json")["rows"]
    old = {(r["task"], r["model"]): r["ok"] for r in b}
    changes = {k: 0 for k in CASES}
    delta = []
    for r in a:
        if r["arm"] == "recursive":
            gap = int(r["ok"]) - int(old[r["task"], r["model"]])
            delta.append(gap)
            changes[r["task"]] += gap
    field.demand(len(old) == len(delta) == len(jobs()), "missing pairs")
    return {
        "wins": delta.count(1),
        "losses": delta.count(-1),
        "ties": delta.count(0),
        "delta": changes,
        "p": pilot.analysis.sign_test(changes.values()),
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "score", *map(str, range(SHARDS))])
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.step == "prepare":
        ROOT.mkdir(exist_ok=True)
    field.demand(
        args.step == "prepare" or (ROOT / "manifest.json").is_file(), "prepare first"
    )
    core.freeze(ROOT / "manifest.json", manifest())
    if args.step == "prepare":
        return
    work = jobs()
    with (
        patch.object(field, "CASES", CASES),
        patch.object(pilot, "CASES", CASES),
        patch.object(pilot, "Lab", field.retry.run.past.ProjectLab),
        patch.object(pilot, "settings", field.settings),
        patch.object(pilot.analysis, "settings", field.settings),
        patch.object(pilot.run, "RESULTS", ROOT),
        patch.object(field, "ROOT", ROOT),
        patch.object(field, "ARMS", ("recursive",)),
        patch.object(field, "jobs", lambda: work),
    ):
        if args.step == "score":
            # Use the same grading path, no three-arm between-baseline comparison.
            with patch.object(pilot.analysis, "compare", lambda rows, arm: None):
                await field.score()
            core.freeze(ROOT / "paired.json", compare())
            print(compare())
        elif args.live:
            for job in work[int(args.step) :: SHARDS]:
                await pilot.trial(*job)
        else:
            parser.error("--live required")


if __name__ == "__main__":
    asyncio.run(main())
