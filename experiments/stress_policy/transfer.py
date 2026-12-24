"""Exploratory transfer to existing public benchmarks. No artificial domain clauses."""

import asyncio
import builtins
import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from experiments.collective_runtime import audit as previous
from experiments.collective_runtime import controls
from experiments.cross_model import data
from experiments.field_trial.tasks import Case

from .run import BASE, original, run, settings

ROOT = BASE / "transfer"
SHARDS = 6
N = 6


def choose(name, rows):
    def order(prefix, i):
        return hashlib.sha256(f"{prefix}:{name}:{i}".encode()).digest()

    excluded = set(sorted(range(len(rows)), key=lambda i: order("cross-v1", i))[:24])
    eligible = []
    for i, r in enumerate(rows):
        if i in excluded:
            continue
        try:
            item = data.public(name, r)
        except (ValueError, SyntaxError, StopIteration):
            continue
        if (
            item["tests"]
            and item["entry"].isidentifier()
            and not hasattr(builtins, item["entry"])
        ):
            eligible.append(i)
    return sorted(eligible, key=lambda i: order("stress-v1", i))[:N]


def challenge():
    cases = {}
    control = {}
    ids = {}
    for name in ("human", "mbpp"):
        rows = data.load(name)
        for i in choose(name, rows):
            key = name + str(i)
            row = rows[i]
            item = data.public(name, row)
            entry = item["entry"]
            public = f"from solution import {entry}\n" + item["tests"] + "\n"
            if name == "human":
                hidden = row["test"] + f"\ncheck({entry})\n"
                control[key] = row["prompt"] + row["canonical_solution"]
            else:
                hidden = "\n".join(row["test_list"][1:]) + "\n"
                control[key] = row["code"]
            ids[key] = row["task_id"]
            cases[key] = Case(
                "sympy",
                "swe",
                f"sympy/utilities/trial_{key}.py",
                "sympy/utilities/iterables.py",
                item["prompt"],
                public,
                hidden,
            )
    return cases, control, ids


CASES, CONTROL, IDS = challenge()


def manifest():
    frozen = original()
    for path in (BASE / "transfer.py", BASE / "run.py", Path(data.__file__)):
        frozen["files"][str(path.relative_to(BASE.parent))] = run.core.fingerprint(
            path.read_text()
        )
    frozen["tasks"] = {key: run.core.fingerprint(vars(c)) for key, c in CASES.items()}
    frozen["ids"] = IDS
    frozen["inputs"] = {k: data.FILES[k][2] for k in ("human", "mbpp")}
    frozen["criterion"] = (
        "Exploratory benchmark slices only. No pooled confirmatory claim. Report all paired outcomes, two-sided exact sign by task, model and corpus totals, verifier coverage and cost. No exclusion or retry."
    )
    return frozen


@contextmanager
def study():
    with (
        patch.object(run, "ROOT", ROOT),
        patch.object(run, "CASES", CASES),
        patch.object(controls, "CONTROL", CONTROL),
        patch.object(run, "settings", settings),
        patch.object(run, "manifest", manifest),
        patch.object(run, "SHARDS", SHARDS),
    ):
        yield


def audit():
    def panel(_later, _active):
        run.demand(
            run.core.fingerprint(manifest())
            == run.core.fingerprint(run.read(ROOT / "manifest.json")),
            "transfer drift",
        )
        return ROOT, CASES

    with study(), patch.object(previous, "panel", panel):
        totals = previous.audit()
    scores = run.read(ROOT / "scores.json")
    for arm in run.ARMS:
        entries = [r for r in scores["rows"] if r["arm"] == arm]
        totals[arm]["corpora"] = {
            k: sum(r["ok"] for r in entries if r["case"].startswith(k))
            for k in ("human", "mbpp")
        }
        totals[arm]["events"] = {
            k: sum(r["events"].get(k, 0) for r in entries)
            for k in (
                "repair-choice",
                "repair-stall",
                "stress-test",
                "crosscheck-replace",
            )
        }
    return {"totals": totals, "pairs": scores["comparisons"]}


async def main():
    if sys.argv[1:] == ["audit"]:
        print(json.dumps(audit(), indent=2))
        return
    with study():
        if sys.argv[1:2] != ["live"]:
            await run.main()
            return
        run.demand(sys.argv[1:] == ["live", "--live"], "explicit live gate required")
        run.demand((ROOT / "manifest.json").is_file(), "prepare first")
        run.core.freeze(ROOT / "manifest.json", manifest())

        async def shard(i):
            p = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "experiments.stress_policy.transfer",
                str(i),
                "--live",
            )
            return await p.wait()

        codes = await asyncio.gather(*(shard(i) for i in range(SHARDS)))
        run.demand(not any(codes), str(codes))


if __name__ == "__main__":
    asyncio.run(main())
