"""Bounded opt-in replication on the existing three project fixtures."""

import argparse
import asyncio
from pathlib import Path
from unittest.mock import patch

from experiments.project_compare.projects import digest
from experiments.swarm_mechanisms import projects
from experiments.swarm_paper import experiment as pilot
from experiments.swarm_policy.followup import lock

ROOT = Path(__file__).resolve().parent
ARMS = ("solo", "flat", "adaptive", "feedback")


def design():
    spec = pilot.manifest()
    spec["config"]["feedback"] = dict(
        pilot.engine.config("adaptive"), swarm_policy="feedback"
    )
    for cfg in spec["config"].values():
        cfg["orchestration"]["cloud_slots"] = 1
        if not (
            cfg["model"] == "qwen/qwen3.5-9b"
            and cfg["provider_only"] == ["primeintellect/bf16"]
            and cfg["max_cost_usd"] <= 0.009
            and cfg["max_total_tokens"] <= 64000
            and cfg["provider_retries"] == 0
            and not cfg["allow_web"]
            and not cfg["learn"]
        ):
            raise ValueError("Unexpected configuration")
    if len(spec["plan"]) != 24 or spec["cap_usd"] > 0.216:
        raise ValueError("Unexpected budget")
    for p in (
        Path(__file__),
        ROOT / "protocol.md",
        Path(projects.__file__),
        ROOT.parent / "swarm_loops/Routing.lean",
    ):
        spec["files"][str(p.relative_to(ROOT.parent))] = digest(p.read_bytes())
    return spec


async def run(live=False, score=False):
    runs = ROOT / "runs"
    with (
        projects.fixtures(),
        patch.multiple(pilot, RUNS=runs, CASES=projects.CASES),
        patch.object(pilot.engine, "ARMS", ARMS),
    ):
        spec = design()
        path = ROOT / "manifest.json"
        if (live or score) and not path.exists():
            raise ValueError("First freeze the design")
        lock(path, spec)
        print(digest(path.read_bytes()), spec["cap_usd"], flush=True)
        with pilot.cohort():
            if live:
                runs.mkdir(exist_ok=True)
                await pilot.generate(spec)
            if live or score:
                rows = pilot.load_rows(spec)
                lock(
                    ROOT / "committed.json",
                    {
                        p.name: digest(p.read_bytes())
                        for p in (pilot.engine.cell(*j) for j in spec["plan"])
                    },
                )
                if not any(r["usage"]["calls"] for r in rows):
                    raise RuntimeError("No completions")
            if score:
                scores = []
                for job, row in zip(spec["plan"], rows, strict=True):
                    result = await pilot.grade(row["case"], row["source"], False)
                    if type(result.get("ok")) is not bool:
                        raise ValueError("Unknown verdict")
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
                lock(ROOT / "scores.json", scores)
                for arm in ARMS:
                    print(arm, sum(r["passed"] for r in scores if r["job"][2] == arm))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--score", action="store_true")
    asyncio.run(run(**vars(parser.parse_args())))
