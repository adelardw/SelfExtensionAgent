"""Follow-up to the frozen first trial, with a separate run directory."""

import argparse
import asyncio
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from experiments.swarm_paper import projects as original

from .run import ROOT, design, digest, lock, pilot, projects

OUT = ROOT / "revision"
TRANSFER = ("idna", "penguins", "lineage")
ARMS = ("adaptive", "feedback")


@contextmanager
def fixtures():
    with (
        patch.object(original, "SWE", {**original.SWE, **projects.SWE}),
        patch.object(original, "PROOFS", {**original.PROOFS, **projects.PROOFS}),
        patch.object(original, "SEEDS", projects.SEEDS),
        patch.multiple(pilot, RUNS=OUT / "runs", CASES=projects.CASES + TRANSFER),
        patch.object(pilot.engine, "ARMS", ARMS),
    ):
        yield


def spec():
    m = design()
    m["plan"] = [job for job in m["plan"] if job[1] not in TRANSFER or not job[0]]
    m["cap_usd"] = round(len(m["plan"]) * 0.009, 6)
    if len(m["plan"]) != 18:
        raise ValueError("Unexpected count")
    for p in (
        Path(__file__),
        OUT / "protocol.md",
        ROOT / "revisions.patch",
        ROOT.parent / "verified_extension/Extension.lean",
    ):
        m["files"][str(p.relative_to(ROOT.parent))] = digest(p.read_bytes())
    return m


async def run(live, score):
    with fixtures(), pilot.cohort():
        m = spec()
        manifest = OUT / "manifest.json"
        if (live or score) and not manifest.exists():
            raise ValueError("Freeze before generation")
        lock(manifest, m)
        print(digest(manifest.read_bytes()), m["cap_usd"], flush=True)
        if live:
            pilot.RUNS.mkdir(exist_ok=True)
            await pilot.generate(m)
        if live or score:
            rows = pilot.load_rows(m)
            lock(
                OUT / "committed.json",
                {
                    p.name: digest(p.read_bytes())
                    for p in (pilot.engine.cell(*j) for j in m["plan"])
                },
            )
        if score:
            scores = []
            for row, job in zip(rows, m["plan"], strict=True):
                result = await pilot.grade(row["case"], row["source"], False)
                if type(result.get("ok")) is not bool:
                    raise ValueError("Inconclusive verdict")
                scores.append(
                    {
                        "job": job,
                        "accepted": result["ok"],
                        "sha": row["sha"],
                        "passed": result["ok"]
                        and row["status"] == "done"
                        and row["public"],
                        "metrics": result.get("metrics"),
                        "axioms": result.get("axioms"),
                    }
                )
            lock(OUT / "scores.json", scores)
            for cases in (projects.CASES, TRANSFER):
                for arm in ARMS:
                    print(
                        cases,
                        arm,
                        sum(
                            s["passed"]
                            for s in scores
                            if s["job"][1] in cases and s["job"][2] == arm
                        ),
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--score", action="store_true")
    asyncio.run(run(**vars(parser.parse_args())))
