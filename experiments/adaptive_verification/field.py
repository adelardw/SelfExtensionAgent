"""Balanced run from scratch. No draft replay and no retries after admission."""

import argparse
import asyncio
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.field_trial.checks import copy_deps, grade

from .run import ROOT as BASE
from .run import core, demand, read, retry
from .tasks import CASES

ROOT = BASE / "field"
pilot = retry.pilot
MODELS = retry.run.MODELS
ARMS = ("solo", "flat", "recursive")
settings_base = pilot.settings


def settings(arm, model):
    return dict(settings_base(arm, model), swarm_crosscheck=arm == "recursive")


def jobs():
    # Order rotates within tasks. One new workspace per job.
    for j in range(3):
        for i, name in enumerate(CASES):
            for m, model in enumerate(MODELS):
                yield name, model, ARMS[(i + m + j) % 3]


def manifest():
    demand(core.inspect()["status"] == "verified", "integrity")
    return {
        "sources": core.fingerprint(core.source_hashes()),
        "files": {
            path.name: core.fingerprint(path.read_text())
            for path in [Path(__file__), BASE / "tasks.py", BASE / "controls.py"]
        },
        "runner": core.fingerprint(Path(pilot.__file__).read_text()),
        "checks": core.fingerprint(
            Path(pilot.analysis.__file__).with_name("checks.py").read_text()
        ),
        "settings": {m: {a: settings(a, m) for a in ARMS} for m in MODELS},
        "releases": pilot.run.SOURCES,
        "jobs": list(jobs()),
        "prompt": pilot.PROMPT,
        "criterion": "Complete within every cap, public pass and independent grade. Need positive delta vs both baselines per domain and per model. Exact paired sign tests clustered by task at .025 per comparison. Exploratory.",
    }


async def prepare():
    from .controls import CONTROL

    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory() as d:
        runtime = Path(d).resolve()
        copy_deps(runtime)
        for name, c in CASES.items():
            demand(
                (pilot.tree(c.repo) / c.reference).is_file()
                and not (pilot.tree(c.repo) / c.target).exists(),
                name,
            )
            good = await grade(c, CONTROL[name], True, runtime)
            demand(good["ok"], name + str(good["output"])[:400])
            bad = await grade(
                c, "  skip" if c.domain == "lean" else "pass", True, runtime
            )
            demand(not bad["ok"], "negative control " + name)
    core.freeze(ROOT / "manifest.json", manifest())


async def score():
    rows = []
    with TemporaryDirectory() as d:
        runtime = Path(d).resolve()
        copy_deps(runtime)
        for name, model, arm in jobs():
            path = pilot.path_for(name, model, arm)
            trial = read(path)
            u = trial["usage"]
            demand(
                (name, model, arm) == (trial["case"], u["model"], trial["arm"])
                and path.with_suffix(".started").is_file(),
                "identity",
            )
            case = CASES[name]
            within = pilot.analysis.within(trial)
            valid = bool(
                trial["answer"].strip()
                and (await grade(case, trial["answer"], True, runtime))["ok"]
            )
            ok = bool(
                valid and trial["public"] and within and trial["status"] == "done"
            )
            rows.append(
                {
                    "task": name,
                    "domain": case.domain,
                    "model": model,
                    "arm": arm,
                    "hash": core.fingerprint(trial),
                    "ok": ok,
                    "within": within,
                    "grade": valid,
                    "public": trial["public"],
                    "calls": u["calls"],
                    "cost": u["cost"],
                    "tokens": u["tokens"],
                    "workers": len(set(trial["actors"]) - {"main"}),
                    "seconds": trial["seconds"],
                    "actions": dict(
                        Counter(
                            e["selected"]
                            for e in trial["events"]
                            if e["kind"] == "swarm-choice"
                        )
                    ),
                }
            )
    totals = {
        arm: {
            key: round(sum(r[key] for r in rows if r["arm"] == arm), 8)
            for key in ["ok", "within", "public", "calls", "cost", "tokens", "workers"]
        }
        for arm in ARMS
    }
    core.freeze(ROOT / "scores.json", {"rows": rows, "totals": totals})
    print(totals)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "score", *map(str, range(9))])
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        await prepare()
        return
    demand((ROOT / "manifest.json").is_file(), "prepare first")
    core.freeze(ROOT / "manifest.json", manifest())
    with (
        patch.object(pilot, "CASES", CASES),
        patch.object(pilot, "Lab", retry.run.past.ProjectLab),
        patch.object(pilot, "settings", settings),
        patch.object(pilot.analysis, "settings", settings),
        patch.object(pilot.run, "RESULTS", ROOT),
    ):
        if args.action == "score":
            await score()
            return
        if not args.live:
            parser.error("--live required")
        for job in list(jobs())[int(args.action) :: 9]:
            await pilot.trial(*job)


if __name__ == "__main__":
    asyncio.run(main())
