import argparse
import asyncio
import functools
import json
import operator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.harness.recovery import fingerprint
from src.harness.swarm import Issue, Swarm
from src.security.integrity import inspect

from .. import run as pilot
from .tasks import TASKS, Case

ROOT = Path(__file__).parent
CFG = pilot.CONFIG


def trial(name, case, reuse, live):
    checks = []
    calls = []
    store = {"empty": ""}
    state = {"unit": "empty", "total": "empty"}
    example, test = case.public

    def save(text):
        k = fingerprint(text)
        store[k] = text
        return k

    def render(row):
        return store[row["unit"]] + "\n\n" + store[row["total"]] + "\n"

    def check(row, full):
        if len(checks) >= 3:
            return None
        src = render(row) if full else store[row["unit"]] + "\ndef total(rows): pass\n"
        spec = Case(
            case.family, case.task, example + ("\n" + test if full else "")
        )
        passed = pilot.check(spec, src)
        checks.append([full, passed])
        return passed

    admitted = False
    if reuse:
        cal = next(
            r
            for r in json.loads((pilot.ROOT / "selection.json").read_text())
            if r["case"] == case.family
        )
        if cal["checks"] and cal["checks"][-1]:
            known = pilot.extract(cal["source"], "prior", ("unit",), pilot.NAMES)
            if "unit" in known:
                state["unit"] = save(known["unit"].body)
                admitted = check(state, False)
                if not admitted:
                    state["unit"] = "empty"

    def verify(row):
        if row["unit"] == "empty":
            return Issue(("unit",), "missing")
        if row["total"] == "empty":
            return Issue(("total",), "compose", ("unit",))
        if check(row, True):
            return True
        return Issue(("total",), "repair", ("unit",))

    def worker(t):
        if len(calls) >= 2:
            raise StopIteration
        data = {
            "goal": case.task,
            "only": t.target,
            "examples": case.public,
            "previous": {k: store[v] for k, v in t.context if v != "empty"},
        }
        system = (
            pilot.SYSTEM
            + " Define ONLY def "
            + t.target
            + "(rows). Treat rows as an iterator. "
            + (
                "Fix the draft failing the public examples."
                if t.evidence == "repair"
                else ""
            )
        )
        prompt = [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(data, sort_keys=True)},
        ]
        key = fingerprint(
            ["transfer", CFG, prompt, len([k for k in calls if k[0] == t.target])]
        )
        calls.append([t.target, key])
        rec = asyncio.run(pilot.request(prompt, "low", key, live))
        units = pilot.extract(rec["source"], t.actor, (t.target,), pilot.NAMES)
        return save(units[t.target].body) if t.target in units else None

    swarm = Swarm(state, budget=6)
    try:
        result = swarm.solve(verify, worker)
    except StopIteration:
        result = None
    return {
        "case": name,
        "reuse": reuse,
        "admitted": admitted,
        "checks": checks,
        "calls": calls,
        "source": render(result) if result else "",
    }


def run(live):
    if inspect()["status"] != "verified":
        raise RuntimeError("integrity")
    pilot.CALLS = ROOT / "calls"
    if live:
        pilot.CALLS.mkdir(exist_ok=True)
    pilot.freeze(
        ROOT / "manifest.json",
        {
            "config": CFG,
            "tasks": {k: v.__dict__ for k, v in TASKS.items()},
            "files": {
                f.name: fingerprint(f.read_text())
                for f in (
                    Path(__file__),
                    ROOT / "hidden.py",
                    ROOT / "protocol.md",
                    pilot.ROOT / "selection.json",
                )
            },
        },
    )

    def pair(name):
        rows = [trial(name, TASKS[name], reuse, live) for reuse in (False, True)]
        print(name, [(r["admitted"], r["checks"]) for r in rows], flush=True)
        return rows

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = functools.reduce(operator.iadd, pool.map(pair, TASKS), [])
    pilot.freeze(ROOT / "selection.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    run(parser.parse_args().live)
