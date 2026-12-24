"""Fresh workspaces, rotated arms, fixed envelopes. No model sees the reference or grading code."""

import argparse
import asyncio
import sys
import json
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
from collections import Counter
from experiments.methods import field
from experiments.field_trial.checks import grade, copy_deps
from .tasks import CASES

core, pilot, demand, read = field.core, field.pilot, field.demand, field.read
BASE = Path(__file__).parent.resolve()
ROOT = BASE / "runs"
MODELS = field.MODELS
ARMS = ("solo", "flat", "previous", "recursive")
SHARDS = 10
CATALOG = read(BASE / "catalogue.json")


def settings(arm, model):
    cfg = field.settings("recursive" if arm == "previous" else arm, model)
    if arm == "recursive":
        cfg["orchestration"].update(CATALOG)
        cfg["adaptive_checks"] = True
    return cfg


def jobs():
    for j in range(len(ARMS)):
        for i, name in enumerate(CASES):
            for m, model in enumerate(MODELS):
                yield name, model, ARMS[(i + m + j) % len(ARMS)]


def manifest():
    base = field.manifest()
    paths = [
        Path(__file__),
        BASE / "tasks.py",
        BASE / "controls.py",
        BASE / "catalogue.json",
        Path(field.__file__),
        Path(core.__file__),
        Path(pilot.run.__file__),
    ]
    base["files"].update(
        {
            str(p.resolve().relative_to(BASE.parent)): core.fingerprint(p.read_text())
            for p in paths
        }
    )
    base.update(
        jobs=list(jobs()),
        settings={m: {a: settings(a, m) for a in ARMS} for m in MODELS},
        criterion="All assignments including errors. Completed, public and independent checks, all caps. Positive delta per model and domain against each of 3 controls, two-sided exact sign by task, p <= .05/3 for each. Exploratory.",
    )
    return base


async def prepare():
    from .controls import CONTROL
    from experiments.field_trial import sources

    for repo in sorted({c.repo for c in CASES.values()}):
        sources.prepare(repo)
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
            demand(not bad["ok"], "negative " + name)
            print(name, "OK", flush=True)
    core.freeze(ROOT / "manifest.json", manifest())


def compare(rows):
    with (
        patch.object(pilot.analysis, "CASES", CASES),
        patch.object(pilot.analysis, "ARMS", ARMS),
        patch.object(pilot.analysis, "MODELS", MODELS),
    ):
        result = {a: pilot.analysis.compare(rows, a) for a in ARMS[:-1]}
        for v in result.values():
            v["met"] = v["met"] and v["task_sign_p"] <= 0.05 / 3
        return result


async def score():
    rows = []
    with TemporaryDirectory() as d:
        runtime = Path(d).resolve()
        copy_deps(runtime)
        for name, m, a in jobs():
            path = pilot.path_for(name, m, a)
            r = read(path)
            u = r["usage"]
            demand(
                (name, m, a) == (r["case"], u["model"], r["arm"])
                and path.with_suffix(".started").is_file(),
                "identity",
            )
            valid = bool(
                r["answer"].strip()
                and (await grade(CASES[name], r["answer"], True, runtime))["ok"]
            )
            within = pilot.analysis.within(r)
            rows.append(
                dict(
                    case=name,
                    model=m,
                    arm=a,
                    domain=CASES[name].domain,
                    hash=core.fingerprint(r),
                    public=r["public"],
                    within=within,
                    grade=valid,
                    ok=bool(valid and r["public"] and within and r["status"] == "done"),
                    calls=u["calls"],
                    cost=u["cost"],
                    tokens=u["tokens"],
                    workers=len(set(r["actors"]) - {"main"}),
                    status=r["status"],
                    seconds=r["seconds"],
                    events=dict(Counter(e["kind"] for e in r["events"])),
                )
            )
    totals = {
        a: {
            k: round(sum(r[k] for r in rows if r["arm"] == a), 8)
            for k in (
                "ok",
                "public",
                "within",
                "grade",
                "calls",
                "cost",
                "tokens",
                "workers",
            )
        }
        for a in ARMS
    }
    comps = compare(rows)
    core.freeze(ROOT / "scores.json", dict(rows=rows, totals=totals, comparisons=comps))
    print(totals, comps)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["prepare", "live", "score", *map(str, range(SHARDS))]
    )
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        await prepare()
        return
    demand((ROOT / "manifest.json").is_file(), "prepare first")
    core.freeze(ROOT / "manifest.json", manifest())
    if args.action != "score" and not args.live:
        parser.error("--live required")
    if args.action == "live":

        async def shard(i):
            p = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "experiments.collective_runtime.run",
                str(i),
                "--live",
            )
            return await p.wait()

        codes = await asyncio.gather(*(shard(i) for i in range(SHARDS)))
        demand(not any(codes), str(codes))
        return
    with (
        patch.object(pilot, "CASES", CASES),
        patch.object(pilot, "Lab", field.retry.run.past.ProjectLab),
        patch.object(pilot, "settings", settings),
        patch.object(pilot.analysis, "settings", settings),
        patch.object(pilot.run, "RESULTS", ROOT),
    ):
        if args.action == "score":
            await score()
            return
        for job in list(jobs())[int(args.action) :: SHARDS]:
            await pilot.trial(*job)


if __name__ == "__main__":
    asyncio.run(main())
