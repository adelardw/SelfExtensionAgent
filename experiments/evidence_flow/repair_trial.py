"""Fresh prefix trial. Same finite tool and conflict cap for both controllers."""

import argparse
import asyncio
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from experiments.swarm_validation import run
from src.harness.finite_repair import FiniteRepair
from src.harness.recursive import Candidate, Recursive

from . import panel
from .run import HERE, F, read

OUT = HERE / "repair"
NAMES = ("single", "flow")
SPECS = {
    f"new{i}": (3701 + 17 * i, *params[1:])
    for i, params in enumerate(panel.SPECS.values(), 1)
}
CAP = 256
FILES = [
    *run.FILES,
    Path(__file__),
    Path(panel.__file__),
    Path("src/harness/evidence_flow.py"),
    Path("src/harness/finite_repair.py"),
]


@contextmanager
def protocol():
    with (
        patch.dict(run.SPECS, SPECS, clear=True),
        patch.multiple(
            run, ARMS=NAMES, solve=panel.solve, Recursive=panel.factory, FILES=FILES
        ),
    ):
        yield


async def repair(task, starts, seed):
    if run.replay(task, starts):
        return {"source": "prefix", "probes": 0, "answer": starts}
    local = FiniteRepair(
        (range(task["deadline"]),) * len(task["rows"]),
        lambda x: len(run.check(task, list(x))),
        lambda x: run.replay(task, list(x)),
        limit=CAP,
        seed=seed,
    )
    controller = Recursive(1, width=1, depth=1)
    candidate = await controller.solve(
        Candidate("main", json.dumps(starts), False),
        None,
        capacity=lambda _: 0,
        finite=local,
    )
    answer = json.loads(candidate.source) if candidate else None
    if candidate and (not run.replay(task, answer) or run.check(task, answer)):
        raise ValueError("unverified local result")
    return {
        "source": "local" if candidate else "defer",
        "probes": local.attempts,
        "answer": answer,
    }


async def audit():
    from experiments.swarm_validation.audit import demand, verify_calls, verify_graph

    with protocol():
        sha = run.freeze(OUT)
        rows = {}
        actual = []
        for i, k in enumerate(SPECS):
            task, _ = run.build(k)
            seed = 6813 + i
            result = {"no_model": await repair(task, None, seed)}
            for model in run.MODELS:

                def load(arm, model=model, k=k, task=task):
                    r = read(OUT / f"{model}-{k}-{arm}.json")
                    demand(
                        (r["model"], r["task"], r["arm"], r["plan"])
                        == (model, k, arm, sha),
                        "cell identity",
                    )
                    verify_calls(r, model)
                    demand(
                        r["seconds"] <= run.LIMITS["seconds"]
                        or r["failure"] == "timeout",
                        "over time",
                    )
                    demand(
                        r["ok"] is (not r["failure"] and run.replay(task, r["answer"])),
                        "replay",
                    )
                    return r

                prefix = load("prefix")
                demand(
                    len(prefix["calls"]) == 1 and not prefix["failure"],
                    "missing prefix",
                )
                actual.extend(prefix["calls"])
                local = await repair(task, prefix["calls"][0]["starts"], seed)
                info = {"repair": local}
                for arm in NAMES:
                    r = load(arm)
                    demand(r["calls"][:1] == prefix["calls"], "first answer mismatch")
                    actual.extend(r["calls"][1:])
                    if not r["failure"]:
                        await verify_graph(task, r)
                    shortcut = local["answer"] is not None
                    info[arm] = {
                        "raw": r["ok"],
                        "tool": shortcut or r["ok"],
                        "raw_calls": len(r["calls"]),
                        "tool_calls": 1 if shortcut else len(r["calls"]),
                        "raw_tokens": sum(c["tokens"] for c in r["calls"]),
                        "tool_tokens": sum(
                            c["tokens"] for c in (prefix if shortcut else r)["calls"]
                        ),
                        "failure": r["failure"],
                    }
                result[model] = info
            rows[k] = result
        total = {
            m: {
                a: {
                    v: sum(r[m][a][v] for r in rows.values())
                    for v in (
                        "raw",
                        "tool",
                        "raw_calls",
                        "tool_calls",
                        "raw_tokens",
                        "tool_tokens",
                    )
                }
                for a in NAMES
            }
            for m in run.MODELS
        }
        return {
            "rows": rows,
            "totals": total,
            "no_model": sum(r["no_model"]["answer"] is not None for r in rows.values()),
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
        path = HERE / "repair_summary.json"
        if path.exists() and read(path) != data:
            raise RuntimeError("Result drift")
        path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
        print(data["totals"], data["no_model"])
