"""Seal all repair trajectories before opening the Exercism audit panel."""

import asyncio
import json
import sys
from collections import defaultdict

from experiments.contrast_repair.dataset import check, decode

from .cohort import prepare
from .run import HERE, RUNS, d, digest, inputs, load, manifest


def seal(data):
    plan = load(HERE / "plan.json")
    if json.loads(json.dumps(manifest(data))) != plan:
        raise ValueError("plan drift")
    files = {}
    for k, m, label in plan["jobs"]:
        key = f"{k}-{m}-{label}"
        raw = (RUNS / (key + ".json")).read_bytes()
        row = json.loads(raw)
        if row["job"] != [k, m, label] or row["seed"] != d.F(data[k, m]["seeds"][m]):
            raise ValueError("wrong starting point")
        files[key] = digest(raw)
    if len(files) != 12 * len(data) or set(files) != {
        p.stem for p in RUNS.glob("*.json")
    }:
        raise ValueError("coverage")
    return files


async def audit(data):
    files = seal(data)
    if files != load(HERE / "seal.json"):
        raise ValueError("seal drift")
    prepare()  # Recompute the split against the pinned archive before any grading.
    withheld = load(HERE / "audit.json")
    public = load(HERE / "public.json")
    candidates = defaultdict(dict)
    for key, expected in files.items():
        raw = (RUNS / (key + ".json")).read_bytes()
        if digest(raw) != expected:
            raise ValueError("receipt drift")
        row = json.loads(raw)
        k = row["job"][0]
        if row["status"] == "interrupted":
            if load(HERE / "reconciliation.json")["interrupted"].get(key) != row:
                raise ValueError("unregistered interruption")
            continue
        for h, source in row["sources"].items():
            if d.F(source) != h:
                raise ValueError("revision")
            candidates[k][h] = source
    sem = asyncio.Semaphore(4)

    async def work(k):
        async with sem:
            scores = {}
            v = public[k]
            if len(withheld[k]) != v["held"]:
                raise ValueError("split")
            panels = [decode(v["tests"]), decode(withheld[k])]
            for h, source in sorted(candidates[k].items()):
                a, flags = await check(k, v["fn"], source, panels[0])
                b, held = await check(k, v["fn"], source, panels[1])
                scores[h] = {"public": flags, "status": [a, b], "held": held}
            return k, scores

    out = dict(await asyncio.gather(*(work(k) for k in sorted(candidates))))
    path = HERE / "grades.json"
    if not path.exists():
        d.g.write(path, out)
    elif load(path) != out:
        raise ValueError("regrade differs")
    print("Graded", sum(map(len, out.values())), "unique exercise-source pairs")


if __name__ == "__main__":
    data = inputs()
    if sys.argv[1:] == ["seal"]:
        d.g.write(HERE / "seal.json", seal(data))
    elif sys.argv[1:] == ["grade"]:
        asyncio.run(audit(data))
    else:
        raise ValueError("phase")
