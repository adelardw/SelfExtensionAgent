"""Blocked, equal-cap study. Only public receipts from a disjoint historical panel."""

import argparse
import asyncio
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from experiments.swarm_holdout import run as pilot
from experiments.swarm_holdout.validation import ProjectLab
from src.harness.repair_policy import export, scope, update

from .controls import CONTROL
from .tasks import CASES

ROOT = Path(__file__).resolve().parent
ARMS = ("solo", "legacy", "cold", "recursive")
MODELS = pilot.run.MODELS
original = pilot.settings
report = pilot.analysis.report


def history(model):
    table = {}
    k = scope(original("recursive", model), "*", False, "*")
    index = MODELS.index(model)
    paths = sorted((pilot.ROOT / "runs").glob(f"*-{index}-recursive.json"))
    assert len(paths) == 9
    for path in paths:
        r = json.loads(path.read_bytes())
        assert r["case"] not in CASES and r["usage"]["model"] == model
        events = r["events"]
        chosen = next((e for e in events if e["kind"] == "selection"), None)
        first = next(
            (
                e
                for e in events
                if e["kind"] in {"contract-allocation", "recursive-group"}
            ),
            None,
        )
        if not first or not chosen or chosen["operation"] != "write":
            continue
        if first["kind"] == "contract-allocation":
            action = "components"
        elif sorted(first["roles"]) == ["reason", "repair"]:
            action = "pair"
        else:
            continue
        # A later owner rewrite cannot turn a failed first search into a win.
        won = bool(
            chosen["passed"]
            and chosen["replaced"]
            and r["public"]
            and sha256(r["answer"].encode()).hexdigest() == chosen["selected"]
        )
        update(table, k, action, won, 0)
    return export(table)


def settings(arm, model):
    assert arm in ARMS
    cfg = original("solo" if arm == "solo" else "recursive", model)
    cfg.update(
        swarm_routing="off" if arm in ("legacy", "solo") else "frozen",
        swarm_research="off",
    )
    if arm == "recursive":
        cfg["swarm_priors"] = history(model)
    return cfg


def jobs(i):
    for j in range(len(MODELS)):
        for k in range(len(ARMS)):
            yield list(CASES)[i], MODELS[(i + j) % 3], ARMS[(i * 3 + j + k) % 4]


def summary(rows):
    # Use the shared aggregations, compare named treatments directly.
    with patch.object(pilot.analysis, "compare", lambda rows, other: {"met": False}):
        stats = report(rows)
    stats["paired"] = {a: pilot.analysis.compare(rows, a) for a in ARMS[:-1]}
    stats["met"] = all(v["met"] for v in stats["paired"].values())
    return stats


def protocol():
    spec = pilot.run.manifest()
    for module in (pilot, pilot.analysis, pilot.controls):
        path = Path(module.__file__)
        spec["scripts"][str(path.relative_to(ROOT.parent))] = pilot.core.fingerprint(
            path.read_text()
        )
    for path in [
        Path(__file__),
        ROOT / "tasks.py",
        ROOT / "controls.py",
        pilot.ROOT / "validation.py",
    ]:
        spec["scripts"][str(path.relative_to(ROOT.parent))] = pilot.core.fingerprint(
            path.read_text()
        )
    spec["criterion"] = (
        "All three paired comparisons at two-sided p <= .025 clustered by task, positive delta for every model and domain. Descriptive pilot, no pooling."
    )
    spec["history"] = {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in sorted((pilot.ROOT / "runs").glob("*-recursive.json"))
    }
    return spec


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "score", *map(str, range(9))])
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    with (
        patch.object(pilot, "CASES", CASES),
        patch.object(pilot, "Lab", ProjectLab),
        patch.dict(pilot.run.CASES, CASES, clear=True),
        patch.object(pilot.controls, "CONTROL", CONTROL),
        patch.object(pilot.run, "RESULTS", ROOT / "runs"),
        patch.object(pilot.analysis, "ROOT", ROOT),
        patch.object(pilot, "settings", settings),
        patch.object(pilot.run, "settings", settings),
        patch.object(pilot.analysis, "settings", settings),
        patch.object(pilot.run, "ARMS", ARMS),
        patch.object(pilot.analysis, "ARMS", ARMS),
        patch.object(pilot.run, "jobs", jobs),
        patch.object(pilot.analysis, "jobs", jobs),
        patch.object(pilot.analysis, "report", summary),
    ):
        if args.action == "prepare":
            (ROOT / "runs").mkdir(parents=True, exist_ok=True)
            for name in sorted({c.repo for c in CASES.values()}):
                print(name, pilot.sources.prepare(name))
            await pilot.controls.check()
        elif not (ROOT / "manifest.json").is_file():
            parser.error("prepare first")
        spec = protocol()
        pilot.core.freeze(ROOT / "manifest.json", spec)
        if args.action == "score":
            with patch.object(pilot.analysis, "manifest", lambda: spec):
                await pilot.analysis.main()
        elif args.action != "prepare":
            if not args.live:
                parser.error("--live required")
            # Each stream cycles across all three domains; all arms for one case/model travel together.
            j = int(args.action)
            for i in range(3):
                idx = (j + 3 * i) % 9
                group = j // 3
                for job in list(jobs(idx))[4 * group : 4 * group + 4]:
                    await pilot.trial(*job)


if __name__ == "__main__":
    asyncio.run(main())
