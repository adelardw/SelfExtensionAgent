"""Offline recovery, 2x2 ablation, then optional separate fallback generation."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.harness.action_recovery import independent_verifier, normalize_reply
from src.harness.actions import ActionSwarm
from src.harness.memory import Interface, Memory
from src.harness.recovery import Journal, fingerprint
from src.harness.swarm import Issue

from ...tasks import CASES
from ..heldout import TESTS
from ..run import LESSONS, ROOT, TARGETS, check, engine, inspect, library

HERE = Path(__file__).parent


def read(p):
    return json.loads(p.read_bytes())


def promote(lib):
    result = {}
    for name, (fact, pattern, _, w, c, r) in LESSONS.items():
        prev = next(
            row
            for row in read(ROOT.parent / "selection.json")
            if row["name"] == name and row["arm"] == "library"
        )
        source = prev["source"] or CASES[name].source
        answers = [
            read(ROOT / "calls" / (ref + ".json"))["source"]
            for ref in read(ROOT / "derived.json")["outcomes"][name]["refs"]
        ]
        result[name] = lib.discover(
            name,
            fact,
            pattern,
            source,
            propose=lambda f, p, x, i, s=source, answers=answers: normalize_reply(
                f, p, s, answers[i]
            ),
            witness=w,
            challenge=c,
            regression=r,
            check=check,
        )
    return result


def trial(aliases, fair, fallback=False, live=False):
    with TemporaryDirectory() as d:
        db = Journal(Path(d) / "db")
        lib = library(db)
        trace = promote(lib) if aliases else {}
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
        s = ActionSwarm(
            initial,
            budget=9,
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
        probes = {k: t[2] for k, t in TARGETS.items()}

        def single(k, ref, p):
            return check(artifacts[ref], p)

        def integrate(state):
            return all(single(k, ref, probes[k]) for k, ref in state.items()) or None

        def verify(state):
            for k, probe in probes.items():
                if not single(k, state[k], probe):
                    return Issue((k,), "public " + k, counterexample=probe)
            return True

        refs = []

        def worker(t):
            if not fallback or refs or t.target != "fields":
                return None
            msgs = [
                {
                    "role": "system",
                    "content": "Write only def unit(a,b) in Python. No annotations, tests or markdown.",
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "goal": "Return in order all nonempty strings in a made only of Unicode decimal digits (category Nd). Reject superscripts and fractions. b unused.",
                            "draft": artifacts[dict(t.context)[t.target]],
                            "public": probes[t.target],
                        }
                    ),
                },
            ]
            ref = fingerprint([msgs, engine.CONFIG])
            refs.append(ref)
            rec = asyncio.run(engine.request(msgs, "low", ref, live))
            unit = engine.extract(rec["source"], t.actor, ("unit",), ("unit",)).get(
                "unit"
            )
            return store(unit.body) if unit else None

        result = s.solve(
            independent_verifier(s, probes, single, integrate) if fair else verify,
            worker,
        )
        parts = {k: artifacts[ref] for k, ref in s.state.items()}
        return {
            "trace": trace,
            "parts": parts,
            "slots": s.used,
            "released": bool(result),
            "actions": [e[2] for e in s.events if e[0] == "action"],
            "calls": refs,
        }


def run(fallback, live):
    assert inspect()["status"] == "verified"
    engine.CALLS = HERE / "calls"
    if live:
        engine.CALLS.mkdir(exist_ok=True)
    configs = (
        {"fallback": (True, True, True)}
        if fallback
        else {
            "base": (False, False),
            "fair": (False, True),
            "aliases": (True, False),
            "both": (True, True),
        }
    )
    output = {k: trial(*v, live=live) for k, v in configs.items()}
    path = "fallback" if fallback else "offline"
    engine.freeze(HERE / (path + "-selection.json"), output)
    results = {}
    for name, row in output.items():
        passed = [
            k
            for k, src in row["parts"].items()
            if check(src, TARGETS[k][2]) and check(src, TESTS[k])
        ]
        results[name] = {
            "passed": passed,
            "released": row["released"],
            "actions": row["actions"],
            "usage": [
                read(engine.CALLS / (ref + ".json"))["usage"] for ref in row["calls"]
            ],
        }
    engine.freeze(HERE / (path + ".json"), results)
    print(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fallback", action="store_true")
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    run(args.fallback, args.live)
