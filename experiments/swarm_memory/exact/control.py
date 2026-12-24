"""Post-hoc control. Same repair instruction on public failure, no history or veto."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from .run import CASES, ROOT, checked, engine, fingerprint, inspect, trial


def run(live):
    if inspect()["status"] != "verified":
        raise RuntimeError("integrity")
    engine.CALLS = ROOT / "control_calls"
    if live:
        engine.CALLS.mkdir(exist_ok=True)
    records = {
        p.stem: json.loads(p.read_bytes()) for p in (ROOT / "calls").glob("*.json")
    }
    old = json.loads((ROOT / "selection.json").read_bytes())
    original = engine.request

    refs = {}

    async def request(messages, effort, key, online):
        data = json.loads(messages[1]["content"])
        assert data["current"] and data["feedback"] != "implement"
        data["repair"] = (
            "Derive an integer invariant. Avoid any floating point intermediate. Use integer arithmetic or math.isqrt. Check signed boundaries and exact ties."
        )
        messages[1]["content"] = json.dumps(data, sort_keys=True)
        refs[key] = fingerprint([key, data])
        return await original(messages, effort, refs[key], online)

    # Share only the first sample, including the same case name and attempt index.
    first = {r["calls"][0] for r in old}

    async def send(messages, effort, key, online):
        if key in first:
            return records[key]
        data = json.loads(messages[1]["content"])
        if not data["current"]:
            return await original(messages, effort, key, online)
        return await request(messages, effort, key, online)

    engine.request = send
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            rows = list(pool.map(lambda name: trial(name, "cold", live), CASES))
    finally:
        engine.request = original
    for row in rows:
        row["arm"] = "instruction"
        row["calls"] = [refs.get(k, k) for k in row["calls"]]
    engine.freeze(ROOT / "control_selection.json", rows)
    passed = []
    for r in rows:
        if r["source"] and checked(
            r["source"] + "\ndef total(rows): pass\n", CASES[r["name"]][2]
        ):
            passed.append(r["name"])
    new = [json.loads(p.read_bytes()) for p in sorted(engine.CALLS.glob("*.json"))]
    base = [records[k] for k in sorted(first)]
    assert len(new) == sum(len(r["calls"]) - 1 for r in rows) <= 16
    result = {
        "passed": passed,
        "tokens": sum(r["usage"]["tokens"] for r in base + new),
        "attempts": len(base + new),
        "extra_usd": sum(r["usage"]["cost"] for r in new),
        "extra_tokens": sum(r["usage"]["tokens"] for r in new),
        "errors": sum(bool(r["error"]) for r in new),
    }
    engine.freeze(ROOT / "control.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    run(parser.parse_args().live)
