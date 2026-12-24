"""Fresh finite iterator transfer experiment. No previous evaluation tasks."""

import argparse
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from src.harness.iterator_repair import buffered_candidate
from src.harness.memory import Interface, Memory
from src.harness.recovery import Journal, fingerprint
from src.harness.swarm import Issue
from src.harness.transfer import CATALOG, Advice, Transfer, TransferSwarm
from src.security.integrity import inspect

from ..run import SYSTEM
from ..seed import SCOPE, check, engine, seeds
from .tasks import CASES

ROOT = Path(__file__).parent
ARMS = ("none", "hint", "action")


def trial(name, arm, lessons, live):
    goal, example = CASES[name]
    store = {"empty": ""}
    calls = []
    actions = []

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
        src = store[dict(t.context)["unit"]]
        proposal = buffered_candidate(t, src, max_items=64) if arm == "action" else None
        if proposal:
            actions.append("buffer")
        else:
            prompt = {
                "goal": "a is a one-shot iterator of at most 64 integers. Buffering permitted. b unused. "
                + goal,
                "draft": src,
                "feedback": t.evidence,
            }
            if arm == "hint" and getattr(t.memory, "rule", None):
                prompt["advice"] = t.memory.rule
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps(prompt, sort_keys=True)},
            ]
            assert len(actions) < 2
            key = fingerprint([name, len(actions), messages, engine.CONFIG, "low"])
            ans = asyncio.run(engine.request(messages, "low", key, live))
            calls.append(key)
            actions.append("hint" if "advice" in prompt else "generate")
            unit = engine.extract(ans["source"], t.actor, ("unit",), ("unit",)).get(
                "unit"
            )
            if not unit:
                return None
            proposal = unit.body
        ref = fingerprint(proposal)
        store[ref] = proposal
        return ref

    owner = "solver-" + name
    with TemporaryDirectory() as d:
        swarm = TransferSwarm(
            {"unit": "empty"},
            owners={"unit": owner},
            budget=5,
            policy="fixed",
            family="finite",
            contract=name,
            run_id=name,
            journal=Journal(Path(d) / "db"),
            memory=Memory("py-v1", {"unit": Interface(name, facts=("one-shot",))}),
            transfer=Transfer(
                SCOPE,
                frozenset({(owner, "unit")}),
                lessons if arm != "none" else (),
                reactive=True,
            ),
            resolve=store.get,
        )
        result = swarm.solve(verify, worker)
    return {
        "arm": arm,
        "name": name,
        "calls": calls,
        "actions": actions,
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
    # A too-long input must fail explicitly rather than silently lose its tail.
    from types import SimpleNamespace

    src = "def unit(a,b): return sum(a)+sum(a)"
    t = SimpleNamespace(
        context=(("unit", fingerprint(src)),),
        target="unit",
        memory=Advice(avoid=("probe",), rule=CATALOG["reread"][1]),
    )
    patch = buffered_candidate(t, src, max_items=64)
    assert check(patch, "unit(iter(range(64)),0)==4032")
    assert check(
        patch,
        "True\ntry:\n    unit(iter(range(65)),0)\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError",
    )
    files = [
        *ROOT.glob("*.py"),
        ROOT / "protocol.md",
        ROOT.parent / "run.py",
        ROOT.parent / "seed.py",
        *(
            Path("src/harness") / p
            for p in (
                "iterator_repair.py",
                "transfer.py",
                "swarm.py",
                "memory.py",
                "recovery.py",
            )
        ),
        Path("experiments/swarm_recovery/run.py"),
    ]
    engine.freeze(
        ROOT / "manifest.json",
        {
            "config": engine.CONFIG,
            "lessons": [asdict(r) for r in lessons],
            "files": {
                str(p.resolve().relative_to(ROOT.parents[2])): fingerprint(
                    p.read_text()
                )
                for p in files
            },
        },
    )

    def group(name):
        a, b, c = [trial(name, arm, lessons, live) for arm in ARMS]
        assert a["calls"][0] == b["calls"][0] == c["calls"][0]
        if "buffer" not in c["actions"]:
            assert a["calls"] == c["calls"]
        print(name, c["actions"], flush=True)
        return a, b, c

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = [r for rr in pool.map(group, CASES) for r in rr]
    engine.freeze(ROOT / "selection.json", rows)
    score(rows)


def score(rows):
    from .hidden import REF, probe

    assert CASES.keys() == REF.keys()
    records = {
        p.stem: json.loads(p.read_bytes()) for p in sorted(engine.CALLS.glob("*.json"))
    }
    assert (
        set(records) == {ref for r in rows for ref in r["calls"]} and len(records) <= 36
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
                        outcomes[key] = check(r["source"], probe(r["name"]))
                    except TimeoutError:
                        outcomes[key] = False
                if outcomes[key]:
                    passed.append(r["name"])
        results[arm] = {
            "passed": passed,
            "public": public,
            "calls": len(refs),
            "tokens": sum(records[k]["usage"]["tokens"] for k in refs),
            "interventions": [
                r["name"] for r in members if set(r["actions"]) - {"generate"}
            ],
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
