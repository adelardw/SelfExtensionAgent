"""One post-hoc correction, using the original assembly unchanged elsewhere."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.harness.swarm import Swarm

from ..run import (
    HERE,
    TARGETS,
    TESTS,
    Interface,
    Issue,
    Journal,
    Memory,
    check,
    engine,
    fingerprint,
    inspect,
    read,
)

ROOT = Path(__file__).parent
OBSERVATION = "unit(['①','0','1²'],0)==['0']"
ALL = """True
for start in range(0,0x110000,1024):
    chars=[chr(i) for i in range(start,start+1024)]
    for batch in (chars,['1'+c for c in chars],[c+'2' for c in chars]):
        assert unit(batch,0)==[s for s in batch if s.isdecimal()]
assert unit(['','1.2','-1','1²','１٢3'],0)==['１٢3']"""


def run(live):
    if inspect()["status"] != "verified":
        raise RuntimeError("integrity")
    engine.CALLS = ROOT / "calls"
    if live:
        engine.CALLS.mkdir(exist_ok=True)
    parts = read(HERE / "fallback-selection.json")["fallback"]["parts"]
    previous = parts["fields"]
    assert not check(previous, OBSERVATION) and not check(previous, ALL)
    store = {fingerprint(previous): previous}
    refs = []

    def verify(state):
        src = store[state["fields"]]
        if check(src, OBSERVATION) and check(src, TARGETS["fields"][2]):
            return True
        return Issue(
            ("fields",), "failed unicode category test", counterexample=OBSERVATION
        )

    def worker(t):
        msgs = [
            {
                "role": "system",
                "content": "Return only a corrected Python function unit(a,b). No explanations or tests. Use Python's built-in Unicode decimal predicate on each entire string. No hardcoded exceptions.",
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "goal": "Return in order all strings in a consisting entirely of Unicode decimal digits (category Nd), excluding empty strings. b unused.",
                        "draft": store[dict(t.context)["fields"]],
                        "failed": OBSERVATION,
                    }
                ),
            },
        ]
        key = fingerprint([msgs, engine.CONFIG])
        refs.append(key)
        ans = asyncio.run(engine.request(msgs, "low", key, live))
        u = engine.extract(ans["source"], t.actor, ("unit",), ("unit",)).get("unit")
        if not u:
            return None
        ref = fingerprint(u.body)
        store[ref] = u.body
        return ref

    with TemporaryDirectory() as d:
        s = Swarm(
            {"fields": fingerprint(previous)},
            budget=3,
            contract="unicode-v2",
            family="repair-suite",
            run_id="correction",
            journal=Journal(Path(d) / "db"),
            memory=Memory("python-v1", {"fields": Interface("unicode-v2")}),
        )
        result = s.solve(verify, worker)
    if result:
        parts["fields"] = store[result["fields"]]
    engine.freeze(ROOT / "selection.json", {"parts": parts, "calls": refs})
    passed = [
        k
        for k, src in parts.items()
        if check(src, TARGETS[k][2])
        and check(src, TESTS[k])
        and (k != "fields" or check(src, ALL))
    ]
    report = {
        "original_full_unicode": False,
        "passed": passed,
        "usage": read(engine.CALLS / (refs[0] + ".json"))["usage"],
    }
    print(report)
    engine.freeze(ROOT / "report.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true")
    run(p.parse_args().live)
