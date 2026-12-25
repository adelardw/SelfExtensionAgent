"""Seal public decisions before rerunning selected modules in fresh sandbox processes."""

import asyncio
import json
import sys

from experiments.contrast_repair.dataset import check, decode

from .design import HERE, RAW, dump, manifest, sha, split
from .report import audit_plan, path, read, valid


def write(name, data):
    with (HERE / name).open("x") as f:
        f.write(dump(data))


def prepare():
    plan = read("plan.json")
    valid(dump(manifest()) == dump(plan), "manifest")
    public, audit = split()
    entries = []
    for i, job in enumerate(plan["jobs"]):
        valid(json.loads((RAW / f"{i}.start").read_bytes()) == job, "start")
        d = json.loads((RAW / f"{i}.json").read_bytes())
        valid(d["job"] == job, "job")
        for x in [d["seed"], *(x for group in d["arms"].values() for x in group)]:
            valid(sha(x.pop("source").encode()) == x["digest"], "digest")
        entries.append(d)
    write("public.json", public)
    write("audit.json", audit)
    write("receipts.json", entries)
    write("seal.json", {"collection": sha(dump(entries).encode())})


async def run():
    records, audit = audit_plan()
    selected = {}
    public = read("public.json")
    for i, entry in enumerate(records):
        k = entry["job"][0]
        raw = json.loads((RAW / f"{i}.json").read_bytes())
        for a in "ABCD":
            rows = path(entry["seed"], entry["arms"], a)
            j = max(range(len(rows)), key=lambda pos: sum(rows[pos]["passed"]))
            if all(rows[j]["passed"]):
                source = path(raw["seed"], raw["arms"], a)[j]["source"]
                h = sha(source.encode())
                valid(h == rows[j]["digest"], "mismatched source")
                selected[k, h] = source
    limit = asyncio.Semaphore(4)
    results = {}

    async def one(k, h, source):
        async with limit:
            s, v = await check(k, "solve", source, decode(public[k]["tests"]))
            t, w = await check(k, "solve", source, decode(audit[k]))
            results.setdefault(k, {})[h] = {"public": v, "held": w, "status": [s, t]}

    await asyncio.gather(*(one(k, h, s) for (k, h), s in selected.items()))
    if (HERE / "grades.json").exists():
        valid(results == read("grades.json"), "grade drift")
    else:
        write("grades.json", results)
    print(len(selected), "unique submitted exercise-program pairs")


if __name__ == "__main__":
    if sys.argv[1:] == ["seal"]:
        prepare()
    elif sys.argv[1:] == ["grade"]:
        asyncio.run(run())
    else:
        raise SystemExit("use seal or grade")
