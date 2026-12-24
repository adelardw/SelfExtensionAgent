"""Fresh deployment test. Run the finite adapter before any network request."""

import argparse
import asyncio
import json
import time
from contextlib import contextmanager
from pathlib import Path
from random import Random
from unittest.mock import patch

from experiments.swarm_validation import run
from experiments.swarm_validation.audit import demand, verify_calls, verify_graph

from . import panel, repair_trial
from .run import HERE, F, read

SPECS = {
    f"gate{i}": (5107 + 31 * i, *params[1:])
    for i, params in enumerate(panel.SPECS.values(), 1)
}
OUT = HERE / "first"
FILES = [*repair_trial.FILES, Path(__file__)]
branch = run.branch


async def local(key):
    task, _ = run.build(key)
    return await repair_trial.repair(task, None, 7311 + list(SPECS).index(key))


async def route(client, model, name, arm, root):
    if arm == "prefix":
        start = time.monotonic()
        result = await local(name)
        elapsed = time.monotonic() - start
        if result["answer"] is None:
            row = await branch(client, model, name, arm, root)
            row["seconds"] += elapsed
            row["probes"] = result["probes"]
            return row
    elif root["calls"]:
        return await branch(client, model, name, arm, root)
    else:
        return {**root, "arm": arm}
    return {
        "model": model,
        "task": name,
        "arm": arm,
        "events": [],
        "winner": "local-repair",
        "answer": result["answer"],
        "ok": True,
        "probes": result["probes"],
        "calls": [],
        "seconds": elapsed,
        "failure": None,
    }


@contextmanager
def protocol():
    with (
        patch.dict(run.SPECS, SPECS, clear=True),
        patch.multiple(
            run,
            ARMS=repair_trial.NAMES,
            solve=panel.solve,
            Recursive=panel.factory,
            FILES=FILES,
            branch=route,
        ),
    ):
        yield


async def audit():
    actual = []
    rows = {}
    with protocol():
        sha = run.freeze(OUT)
        for i, k in enumerate(SPECS):
            task, _ = run.build(k)
            result = await local(k)
            rng = Random(7311 + i)
            random_result = False
            for _ in range(repair_trial.CAP):
                x = [rng.randrange(task["deadline"]) for _ in task["rows"]]
                if run.replay(task, x):
                    random_result = True
                    break
            solved = result["answer"] is not None
            details = {
                "local": solved,
                "random_with_replacement": random_result,
                "probes": result["probes"],
            }
            for m in run.MODELS:
                for arm in ("prefix", *repair_trial.NAMES):
                    r = read(OUT / f"{m}-{k}-{arm}.json")
                    demand(
                        (r["model"], r["task"], r["arm"], r["plan"])
                        == (m, k, arm, sha),
                        "wrong receipt",
                    )
                    verify_calls(r, m)
                    demand(
                        r["seconds"] <= run.LIMITS["seconds"]
                        or r["failure"] == "timeout",
                        "wall time",
                    )
                    demand(
                        r["ok"] is (not r["failure"] and run.replay(task, r["answer"])),
                        "replay mismatch",
                    )
                    demand(solved == (not r["calls"]), "unexpected model access")
                    if solved:
                        demand(
                            r["answer"] == result["answer"]
                            and r["winner"] == "local-repair"
                            and not r["events"],
                            "wrong answer",
                        )
                    if arm == "prefix":
                        root = r
                        demand(root["probes"] == result["probes"], "wrong charge")
                        actual.extend(root["calls"])
                        continue
                    if not solved:
                        demand(
                            r["calls"][:1] == root["calls"]
                            and r["seconds"] >= root["seconds"],
                            "different prefix",
                        )
                        if not r["failure"]:
                            await verify_graph(task, r)
                        actual.extend(r["calls"][1:])
                    details[f"{m}-{arm}"] = {
                        "solved": r["ok"],
                        "calls": len(r["calls"]),
                        "failure": r["failure"],
                    }
            rows[k] = details
    return {
        "rows": rows,
        "actual_calls": len(actual),
        "actual_tokens": sum(c["tokens"] for c in actual),
        "actual_usd": round(sum(c["usd"] for c in actual), 8),
        "digest": F([read(p) for p in sorted(OUT.glob("*.json"))]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("freeze", "live", "audit"))
    args = p.parse_args()
    with protocol():
        print(run.freeze(OUT))
        if args.step == "live":
            asyncio.run(run.main(OUT, 4))
    if args.step == "audit":
        data = asyncio.run(audit())
        path = HERE / "first_summary.json"
        if path.exists() and read(path) != data:
            raise RuntimeError("Result drift")
        path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
        print(data["actual_calls"], sum(r["local"] for r in data["rows"].values()))
