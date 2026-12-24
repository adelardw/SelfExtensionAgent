"""Exploratory second generation. Prior failures become public, next contracts stay isolated."""

import argparse
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from src.harness.actions import ActionSwarm, Library
from src.harness.memory import Interface, Memory
from src.harness.recovery import Journal, fingerprint
from src.harness.swarm import Issue

from ..discover import engine, inspect
from ..register import check, library
from .targets import TARGETS

ROOT = Path(__file__).parent
# Match surface is supplied by the host. The model designs the replacements.
LESSONS = {
    "floor": (
        "integer-floor-division",
        "math.floor(X / Y)",
        "Integer floor of X divided by positive Y. Signed arbitrary-size integers.",
        "unit(2**85-1,2)==2**84-1",
        "unit(-2**111-1,2)==-2**110-1",
        "unit(14,3)==4",
    ),
    "decimal": (
        "unicode-decimal",
        "X.isdigit()",
        "X is a Unicode string. Return True only if nonempty and all characters decimal digits.",
        "unit('²',0) is False",
        "unit('³',0) is False",
        "unit('٢',0) is True",
    ),
    "nearest": (
        "half-threshold",
        "X / 2",
        "The result is used only to compare an integer remainder with exactly half of positive integer X. Avoid overflow and preserve exact ties.",
        "unit(2**1200+1,2**1201+1)==1",
        "unit(2**75+1,2**76+1)==1",
        "unit(5,2)==2",
    ),
}


def run(live):
    if inspect()["status"] != "verified":
        raise RuntimeError("integrity")
    engine.CALLS = ROOT / "calls"
    if live:
        engine.CALLS.mkdir(exist_ok=True)
    files = [
        *ROOT.glob("*.py"),
        ROOT / "protocol.md",
        ROOT.parent / "selection.json",
        Path("src/harness/actions.py"),
    ]
    engine.freeze(
        ROOT / "manifest.json",
        {
            "config": engine.CONFIG,
            "files": {
                str(p.resolve().relative_to(ROOT.parents[2])): fingerprint(
                    p.read_text()
                )
                for p in files
            },
        },
    )
    with TemporaryDirectory() as d:
        db = Journal(Path(d) / "db")
        lib = library(db)
        before = lib.snapshot("destination")

        def group(name):
            fact, pattern, goal, w, c, r = LESSONS[name]
            previous = next(
                row
                for row in json.loads((ROOT.parent / "selection.json").read_bytes())
                if row["name"] == name and row["arm"] == "library"
            )
            source = previous["source"]
            if not source:
                from ..tasks import CASES

                source = CASES[name].source
            refs = []

            def propose(tag, expr, witness, i):
                msgs = [
                    {
                        "role": "system",
                        "content": "Only output one Python expression replacing a faulty subexpression. No surrounding text, code fences or definitions. Use only its input placeholder names and exact operations: //, %, +, -, *, comparisons, and, or, .isdigit(), .isascii(), .isdecimal(), optional if/else, integer constants 0 1 2. No float, imports, libraries.",
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "goal": goal,
                                "replace": expr,
                                "failed": witness,
                                "source": source,
                                "attempt": i + 1,
                            },
                            sort_keys=True,
                        ),
                    },
                ]
                key = fingerprint([name, msgs, engine.CONFIG])
                refs.append(key)
                return asyncio.run(engine.request(msgs, "low", key, live))["source"]

            trace = lib.discover(
                name,
                fact,
                pattern,
                source,
                propose=propose,
                check=check,
                witness=w,
                challenge=c,
                regression=r,
            )
            print(name, trace, flush=True)
            return name, {"trace": trace, "refs": refs}

        with ThreadPoolExecutor(max_workers=3) as pool:
            outcomes = dict(pool.map(group, LESSONS))
        rules = lib.snapshot("destination")
        engine.freeze(
            ROOT / "derived.json",
            {
                "rules": [asdict(r) for r in rules if r not in before],
                "outcomes": outcomes,
            },
        )
        assert len(rules) >= len(before)
        lib = Library(Journal(Path(d) / "db"), "public", "python-v1")
        artifacts = {}

        def store(src):
            ref = fingerprint(src)
            artifacts[ref] = src
            return ref

        initial = {k: store(t[1]) for k, t in TARGETS.items()}
        owners = {
            k: ("text" if t[0] in ("ascii-char", "unicode-decimal") else "numeric")
            for k, t in TARGETS.items()
        }

        def verify(state):
            for k, (_, _, probe) in TARGETS.items():
                if not check(artifacts[state[k]], probe):
                    return Issue((k,), "public " + k, counterexample=probe)
            return True

        s = ActionSwarm(
            initial,
            budget=2 * len(initial) + 1,
            owners=owners,
            grants={
                a: {k for k in owners if owners[k] == a} for a in set(owners.values())
            },
            library=lib,
            contract="destination",
            family="repair-suite",
            run_id="assembly",
            journal=db,
            memory=Memory(
                "python-v1",
                {k: Interface(k, facts=(v[0],)) for k, v in TARGETS.items()},
            ),
            recipients={(a, k) for k, a in owners.items()},
            resolve=artifacts.get,
            store=store,
        )
        # One unresolved component can block a joint release. Report components separately.
        result = s.solve(verify, lambda t: None)
        state = s.state
        engine.freeze(
            ROOT / "selected.json",
            {
                "released": bool(result),
                "parts": {k: artifacts[v] for k, v in state.items()},
                "events": [e for e in s.events if e[0] == "action"],
            },
        )
        from .heldout import TESTS

        passed = [
            k
            for k in state
            if check(artifacts[state[k]], TARGETS[k][2])
            and check(artifacts[state[k]], TESTS[k])
        ]
        records = [
            json.loads(p.read_bytes()) for p in sorted(engine.CALLS.glob("*.json"))
        ]
        assert len(records) == 6
        report = {
            "passed": passed,
            "released": bool(result),
            "tokens": sum(r["usage"]["tokens"] for r in records),
            "cost": sum(r["usage"]["cost"] for r in records),
            "errors": sum(bool(r["error"]) for r in records),
        }
        print(report)
        engine.freeze(ROOT / "report.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true")
    run(p.parse_args().live)
