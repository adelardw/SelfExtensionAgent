"""Exploratory replay. Extract bounded explicit examples from public text only."""

import asyncio
import json
import re

from src.harness.refutation import literal_pairs

from . import run as r


def examples(text, name):
    """Recognize unambiguous single-line equations and abstain on conflicts."""
    pairs = []
    for line in text.splitlines():
        line = line.strip().removeprefix(">>> ").removeprefix("assert ")
        if not line.startswith(name + "(") or len(line) > 1024:
            continue
        if "==" not in line or "==>" in line:
            line = re.sub(r"^(.*\))\s*(?:==>|->)\s*", r"\1 == ", line, count=1)
        for args, y in literal_pairs("assert " + line, name):
            if any(args == x and y != v for x, v in pairs):
                return []
            if [args, y] not in pairs:
                pairs.append([args, y])
    return pairs[:16]


def specification(record):
    name = record["entry_point"]
    pairs = examples(record["prompt"], name)
    if not pairs:
        return None
    if not name.isidentifier():
        raise ValueError("invalid name")
    # Only repr of bounded literals, no original code or private expected values.
    return {
        "entry_point": name,
        "base_input": [x for x, _ in pairs],
        "prompt": "",
        "canonical_solution": f"def {name}(*x):\n    return next(y for a,y in {pairs!r} if a==list(x))\n",
    }


async def replay():
    records, jobs = r.design()
    checked, changed = [], []
    scores = json.loads((r.DATA / "scores.json").read_text())
    for k, i, _ in jobs:
        name = f"{k}-{i}"
        raw = json.loads((r.DATA / f"{name}.json").read_text())
        if r.digest(raw) != scores[name]["hash"]:
            raise ValueError(name)
        seeds = raw["seeds"]
        if not all(z["failed"] == [] for z in seeds):
            continue
        spec = specification(records[k])
        if not spec:
            continue
        results = [await r.tasks.grade(spec, z["source"]) for z in seeds]
        checked.append(name)
        if results[0] and results[1] == []:
            changed.append(
                {
                    "block": name,
                    "before": scores[name][seeds[0]["input"]],
                    "after": scores[name][seeds[1]["input"]],
                }
            )
    return {"checked_ties": checked, "changed": changed}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), indent=2))
