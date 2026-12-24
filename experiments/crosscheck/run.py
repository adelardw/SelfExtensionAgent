"""Blocked, paired comparison. Intervention is swarm_crosscheck."""

import argparse
import asyncio
from pathlib import Path
from unittest.mock import patch

from experiments.repair_routing import run as past
from src.harness import crosscheck
from src.harness.probes import probe
from src.harness.verification import generate

from .controls import CONTROL
from .tasks import CASES

ROOT = Path(__file__).resolve().parent
pilot = past.pilot
MODELS = past.MODELS
ARMS = ("legacy", "recursive")


def settings(arm, model):
    if arm not in ARMS:
        raise ValueError(arm)
    return dict(
        past.settings("recursive", model),
        swarm_verification=True,
        swarm_crosscheck=arm == "recursive",
    )


def jobs(i):
    for j in range(len(MODELS)):
        for k in range(len(ARMS)):
            yield list(CASES)[i], MODELS[(i + j) % 3], ARMS[(3 * i + j + k) % 2]


def summary(rows):
    with patch.object(pilot.analysis, "compare", lambda rows, other: {"met": False}):
        stats = past.report(rows)
    comparison = pilot.analysis.compare(rows, "legacy")
    comparison["domain_delta"].pop("lean")
    comparison["met"] = (
        comparison["task_sign_p"] <= 0.05
        and min(comparison["domain_delta"].values()) > 0
        and min(comparison["model_delta"].values()) > 0
    )
    stats["paired"] = {"legacy": comparison}
    stats["met"] = comparison["met"]
    return stats


def protocol():
    spec = pilot.run.manifest()
    for module in (pilot, pilot.analysis, pilot.controls, past):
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
        "Paired two-sided sign test clustered by task at .05, positive delta for every model and both domains. "
        "Both arms use recursive routing with identical frozen history and verification enabled. "
        "Only recursive enables crosscheck. Report ties, errors and before/after artifact grades separately."
    )
    return spec


async def prepare():
    (ROOT / "runs").mkdir(parents=True, exist_ok=True)
    (ROOT / "incumbents").mkdir(exist_ok=True)
    for name in sorted({c.repo for c in CASES.values()}):
        pilot.sources.prepare(name)
    await pilot.controls.check()
    for key, c in CASES.items():
        assert (pilot.tree(c.repo) / c.reference).is_file()
        assert not (pilot.tree(c.repo) / c.target).exists()
        assert crosscheck.panel(c.goal(), c.public)
        laws = generate(c.goal(), c.public)
        control = await probe(
            CONTROL[key], laws, prepare=pilot.copy_deps if c.domain == "ml" else None
        )
        assert control and len(control.passed) == len(laws), (key, control)


async def trial(name, model_id, arm):
    path = pilot.path_for(name, model_id, arm)
    if path.exists():
        return
    original = crosscheck.reconsider

    async def capture(search, source, remaining):
        pilot.core.guard_text(source)
        pilot.core.freeze(
            ROOT / "incumbents" / path.name,
            {"source": source, "hash": crosscheck.fingerprint(source)},
        )
        return await original(search, source, remaining)

    with patch.object(crosscheck, "reconsider", capture):
        await pilot.trial(name, model_id, arm)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "score", *map(str, range(9))])
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    with (
        patch.object(pilot, "CASES", CASES),
        patch.object(pilot, "Lab", past.ProjectLab),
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
            await prepare()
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
            for index in range(int(args.action), 3 * len(CASES), 9):
                i, j = divmod(index, 3)
                for job in list(jobs(i))[2 * j : 2 * j + 2]:
                    await trial(*job)


if __name__ == "__main__":
    asyncio.run(main())
