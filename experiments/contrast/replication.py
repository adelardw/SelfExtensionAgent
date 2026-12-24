"""Disjoint follow-up, one paid command. Shared generator and independent output root."""

import argparse
import ast
import asyncio
import json
import random
import warnings
from pathlib import Path
from unittest.mock import patch

from . import generate as g
from . import score

HERE = Path(__file__).resolve().parent
OUT = HERE / "replication"
N = 96


def fresh():
    used = set(json.loads((HERE / "exclude.json").read_text())) | {
        r["task_id"] for r in g.cases().values()
    }
    pool = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for r in g.records("MbppPlus"):
            if (
                r["task_id"] in used
                or r["atol"]
                or len(r["base_input"]) < 3
                or len(r["plus_input"]) < 50
                or len(g.split(r)[1]) < 18
                or len(r["prompt"]) > 1300
            ):
                continue
            tree = ast.parse(r["prompt"] + r["canonical_solution"])
            if sum(isinstance(n, ast.FunctionDef) for n in tree.body) == 1:
                pool.append(r)
    pool.sort(key=lambda r: (-len(r["canonical_solution"]), r["task_id"]))
    return {r["task_id"].replace("/", "_"): r for r in pool[:N]}


def plan():
    from experiments.swarm_validation import cloud

    jobs = [[k, m] for k in followup for m in g.MODELS]
    if len(jobs) != 2 * N:
        raise ValueError("incomplete")
    random.Random(147120).shuffle(jobs)
    return json.loads(
        json.dumps(
            {
                "jobs": jobs,
                "limits": g.LIMITS,
                "models": cloud.MODELS,
                "sources": g.SOURCES,
                "files": {
                    p.name: g.sha(p.read_bytes())
                    for p in (
                        Path(__file__),
                        Path(cloud.__file__),
                        HERE / "plan.json",
                        HERE / "generate.py",
                        HERE / "replication.md",
                        HERE / "select_bank.py",
                        HERE / "score.py",
                        HERE / "priority.py",
                    )
                },
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("freeze", "live", "controls", "score"))
    action = p.parse_args().action
    OUT.mkdir(exist_ok=True)
    followup = fresh()
    if action == "freeze":
        g.write(OUT / "plan.json", plan())
    elif action == "live":
        with patch.multiple(
            g, HERE=OUT, plan=plan, cases=lambda: followup, MAX_REQUESTS=N * 6
        ):
            asyncio.run(g.live())
    else:
        with patch.multiple(score, HERE=OUT, plan=plan, cases=lambda: followup):
            asyncio.run(score.main(action == "controls"))
