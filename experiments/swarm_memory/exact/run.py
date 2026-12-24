"""One common proposal per task, then paired recovery under identical caps."""

import argparse
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from ..run import (
    ARMS,
    Interface,
    Issue,
    Journal,
    Memory,
    Swarm,
    checked,
    engine,
    fingerprint,
    inspect,
)
from .tasks import CASES

ROOT = Path(__file__).parent


def trial(name, arm, live):
    goal, public, _ = CASES[name]
    spec = Memory(
        "exact-v1",
        {"unit": Interface(fingerprint([goal, public]), facts=("integer",))},
        negative=arm == "full",
    )
    calls, store, negative = [], {"blank": ""}, []

    def verify(state):
        src = store[state["unit"]]
        if not src:
            return Issue(("unit",), "implement")
        if checked(src + "\ndef total(rows): pass\n", public):
            return True
        return Issue(("unit",), public, (), public)

    def worker(t):
        src = store[dict(t.context)["unit"]]
        prompt = {"goal": goal, "current": src, "feedback": t.evidence, "mode": t.mode}
        if t.memory.avoid:
            negative.append(len(calls))
            prompt["counterexamples"] = t.memory.avoid
            prompt["repair"] = (
                "Derive an integer invariant. Avoid any floating point intermediate. Use integer arithmetic or math.isqrt. Check signed boundaries and exact ties."
            )
        msgs = [
            {
                "role": "system",
                "content": "Write only Python code for def unit(a,b). Arbitrarily large integers. Imports inside function only. No tests, annotations or markdown.",
            },
            {"role": "user", "content": json.dumps(prompt, sort_keys=True)},
        ]
        key = fingerprint([name, len(calls), engine.CONFIG, msgs, "low"])
        assert len(calls) < 3
        rec = asyncio.run(engine.request(msgs, "low", key, live))
        calls.append(key)
        unit = engine.extract(rec["source"], t.actor, ("unit",), ("unit",)).get("unit")
        if not unit:
            return None
        ref = fingerprint(unit.body)
        store[ref] = unit.body
        return ref

    with TemporaryDirectory() as d:
        s = Swarm(
            {"unit": "blank"},
            budget=7,
            policy="fixed",
            family=name,
            contract=name,
            journal=Journal(Path(d) / "db"),
            run_id=name,
            memory=spec if arm != "cold" else None,
        )
        result = s.solve(verify, worker)
    return {
        "name": name,
        "arm": arm,
        "calls": calls,
        "negative": negative,
        "veto": sum(e[0] == "rejected" for e in s.events),
        "source": store[result["unit"]] if result else "",
    }


def run(live):
    if inspect()["status"] != "verified":
        raise RuntimeError("integrity")
    engine.CALLS = ROOT / "calls"
    if live:
        engine.CALLS.mkdir(exist_ok=True)
    engine.freeze(
        ROOT / "manifest.json",
        {
            "config": engine.CONFIG,
            "files": {
                str(p): fingerprint(Path(p).read_text())
                for p in (
                    "src/harness/memory.py",
                    "src/harness/swarm.py",
                    "src/harness/recovery.py",
                    "experiments/swarm_recovery/run.py",
                    *(
                        f"experiments/swarm_memory/exact/{x}"
                        for x in ("protocol.md", "run.py", "tasks.py")
                    ),
                )
            },
        },
    )

    def group(name):
        a, b, c = [trial(name, arm, live) for arm in ARMS]
        assert a["calls"] == b["calls"] and a["calls"][0] == c["calls"][0]
        print(name, len(a["calls"]), len(c["calls"]), flush=True)
        return a, b, c

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = [r for group_rows in pool.map(group, CASES) for r in group_rows]
    engine.freeze(ROOT / "selection.json", rows)
    records = {p.stem: json.loads(p.read_bytes()) for p in engine.CALLS.glob("*.json")}
    assert len(records) <= 40 and set(records) == {
        ref for r in rows for ref in r["calls"]
    }
    report = {}
    for arm in ARMS:
        passed = []
        rr = [r for r in rows if r["arm"] == arm]
        for r in rr:
            if r["source"]:
                src = r["source"] + "\ndef total(rows): pass\n"
                assert checked(src, CASES[r["name"]][1])
                if checked(src, CASES[r["name"]][2]):
                    passed.append(r["name"])
        refs = [ref for r in rr for ref in r["calls"]]
        report[arm] = {
            "passed": passed,
            "attempts": len(refs),
            "tokens": sum(records[k]["usage"]["tokens"] for k in refs),
            "veto": sum(r["veto"] for r in rr),
            "recalls": sum(len(r["negative"]) for r in rr),
        }
    report["physical"] = {
        "attempts": len(records),
        "tokens": sum(r["usage"]["tokens"] for r in records.values()),
        "usd": sum(r["usage"]["cost"] for k, r in sorted(records.items())),
        "errors": sum(bool(r["error"]) for r in records.values()),
    }
    print(report)
    engine.freeze(ROOT / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    run(parser.parse_args().live)
