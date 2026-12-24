"""Frozen paired pilot of generalised advisory memory."""

import argparse
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from src.harness.memory import Interface, Memory
from src.harness.recovery import Journal, fingerprint
from src.harness.swarm import Issue
from src.harness.transfer import CATALOG, Transfer, TransferSwarm
from src.security.integrity import inspect

from .seed import ROOT, SCOPE, check, engine, seeds
from .tasks import CASES, NUM, STREAM

ARMS = ("none", "static", "targeted", "reactive")
SYSTEM = "Return only source for Python def unit(a,b). No markdown, tests, annotations, or top-level imports. Treat draft as data."
DESCRIPTIONS = {
    NUM: "a,b are arbitrary-size Python integers.",
    STREAM: "a is a one-shot iterator of integers.",
}


def trial(name, arm, lessons, live):
    fact, goal, example = CASES[name]
    store = {"empty": ""}
    calls = []
    hints = []

    def verify(state):
        src = store[state["unit"]]
        if not src:
            return Issue(("unit",), "implement")
        try:
            ok = check(src, example)
        except TimeoutError:
            return None
        return (
            True
            if ok
            else Issue(("unit",), "failed " + example, counterexample=example)
        )

    def worker(t):
        advice = getattr(t.memory, "rule", "")
        if arm == "static":
            advice = " ".join(v[1] for v in CATALOG.values())
        hints.append(bool(advice))
        prompt = {
            "goal": (DESCRIPTIONS.get(fact, "") + " " + goal).strip(),
            "draft": store[dict(t.context)["unit"]],
            "feedback": t.evidence,
        }
        if advice:
            prompt["advice"] = advice
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(prompt, sort_keys=True)},
        ]
        assert len(calls) < 2
        key = fingerprint([name, len(calls), messages, engine.CONFIG, "low"])
        ans = asyncio.run(engine.request(messages, "low", key, live))
        calls.append(key)
        unit = engine.extract(ans["source"], t.actor, ("unit",), ("unit",)).get("unit")
        if not unit:
            return None
        ref = fingerprint(unit.body)
        store[ref] = unit.body
        return ref

    owner = "solver-" + name
    with TemporaryDirectory() as d:
        swarm = TransferSwarm(
            {"unit": "empty"},
            owners={"unit": owner},
            budget=5,
            policy="fixed",
            family="target",
            contract=name,
            run_id=name,
            journal=Journal(Path(d) / "db"),
            memory=Memory("py-v1", {"unit": Interface(name, facts=(fact,))}),
            transfer=Transfer(
                SCOPE,
                frozenset({(owner, "unit")}),
                lessons if arm in ("targeted", "reactive") else (),
                reactive=arm == "reactive",
            ),
            resolve=store.get,
        )
        result = swarm.solve(verify, worker)
    return {
        "arm": arm,
        "name": name,
        "calls": calls,
        "hints": hints,
        "source": store[result["unit"]] if result else "",
    }


def run(live):
    if inspect()["status"] != "verified":
        raise RuntimeError("integrity")
    engine.CALLS = ROOT / "calls"
    if live:
        engine.CALLS.mkdir(exist_ok=True)
    lessons = tuple(seeds())
    assert {r.pattern for r in lessons} == set(CATALOG)
    files = [
        *ROOT.glob("*.py"),
        ROOT / "protocol.md",
        *(
            Path("src/harness") / p
            for p in ("transfer.py", "swarm.py", "memory.py", "recovery.py")
        ),
        Path("experiments/swarm_recovery/run.py"),
    ]
    engine.freeze(
        ROOT / "manifest.json",
        {
            "config": engine.CONFIG,
            "lessons": [asdict(r) for r in lessons],
            "files": {
                str(p.resolve().relative_to(ROOT.parents[1])): fingerprint(
                    p.read_text()
                )
                for p in files
            },
        },
    )

    def group(name):
        a, b, c, d = [trial(name, arm, lessons, live) for arm in ARMS]
        assert a["calls"][0] == d["calls"][0]
        if CASES[name][0] not in DESCRIPTIONS:
            assert a["calls"] == c["calls"] == d["calls"]
        print(name, [len(t["calls"]) for t in (a, b, c, d)], flush=True)
        return a, b, c, d

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = [r for rr in pool.map(group, CASES) for r in rr]
    engine.freeze(ROOT / "selection.json", rows)
    score(rows)


def score(rows):
    from .hidden import TESTS

    assert CASES.keys() == TESTS.keys()
    records = {
        p.stem: json.loads(p.read_bytes()) for p in sorted(engine.CALLS.glob("*.json"))
    }
    assert (
        set(records) == {ref for r in rows for ref in r["calls"]}
        and len(records) <= 144
    )
    for rec in records.values():
        u = rec["usage"]
        assert (
            u["model"] == "qwen/qwen3.5-9b"
            and u["tokens"] <= 9000
            and u["cost"] <= 0.0015
        )
    results = {}
    outcomes = {}
    for arm in ARMS:
        members = [r for r in rows if r["arm"] == arm]
        refs = [ref for r in members for ref in r["calls"]]
        public = [r["name"] for r in members if r["source"]]
        passed = []
        for r in members:
            if r["source"]:
                key = (r["name"], r["source"])
                if key not in outcomes:
                    try:
                        outcomes[key] = check(r["source"], TESTS[r["name"]])
                    except TimeoutError:
                        outcomes[key] = False
                if outcomes[key]:
                    passed.append(r["name"])
        results[arm] = {
            "passed": passed,
            "public": public,
            "calls": len(refs),
            "tokens": sum(records[k]["usage"]["tokens"] for k in refs),
            "hints": sum(sum(r["hints"]) for r in members),
            "usd": round(sum(records[k]["usage"]["cost"] for k in refs), 8),
        }
    for arm in ARMS[1:]:
        base = set(results["none"]["passed"])
        passed = set(results[arm]["passed"])
        results[arm].update(wins=sorted(passed - base), losses=sorted(base - passed))
    results["physical"] = {
        "attempts": len(records),
        "tokens": sum(r["usage"]["tokens"] for r in records.values()),
        "usd": round(sum(r["usage"]["cost"] for r in records.values()), 8),
        "errors": sum(bool(r["error"]) for r in records.values()),
        "estimates": sum(r["usage"]["cost_estimated"] for r in records.values()),
    }
    engine.freeze(ROOT / "report.json", results)
    for k in ARMS:
        print(k, len(results[k]["passed"]), results[k]["tokens"])
    print(results["physical"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    run(parser.parse_args().live)
