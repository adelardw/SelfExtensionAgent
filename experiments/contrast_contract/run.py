"""Compare two contracts in a shared task adapter. Only public examples at collection."""

import asyncio
import json
import sys

import httpx
from dotenv import dotenv_values

from experiments.contrast_feedback.run import (
    Meter,
    check,
    decode,
    require_integrity,
    trial,
)

from .report import HERE, design, dump, read, sha, valid

OUT = HERE.parents[1] / "data/eval/contrast-contract"
HINT = "Use only the following standard library modules if needed: math, re, collections, datetime, calendar, string, itertools, functools, statistics, typing, operator, decimal, time, dataclasses, abc, numbers, enum, types, copy, fractions, bisect, random, heapq, email, urllib. No sys, third party imports, I/O, network, eval, exec, open, input, compile, dynamic attribute access, reflection, private dunder access or command execution."


def write(p, x):
    with p.open("x") as f:
        f.write(dump(x))


def question(public, k, a):
    item = public[k]
    text = item["prompt"]
    prop = text.split("for property ", 1)[1].split(". data is", 1)[0]
    doc = text.split("No I/O.\n", 1)[1].rsplit("\nExample: solve(", 1)[0]
    q = {"instructions": doc, "property": prop, "tests": item["tests"][:2]}
    if a == "B":
        q["sandbox_contract"] = HINT
    return q


async def run():
    require_integrity()
    valid(design() == read("plan.json"), "plan")
    OUT.mkdir(exist_ok=False)
    key = dotenv_values(HERE.parents[1] / ".env")["OPEN_ROUTER_API_KEY"]
    public = read("../contrast_fork/public.json")
    jobs = asyncio.Queue()
    for i, job in enumerate(design()["jobs"]):
        jobs.put_nowait((i, job))
    async with httpx.AsyncClient(
        headers={"Authorization": "Bearer " + key}, timeout=48, follow_redirects=False
    ) as client:
        cloud = Meter(client)

        async def worker():
            while not cloud.stop and not jobs.empty():
                i, j = jobs.get_nowait()
                k, _m, a = j
                write(OUT / f"{i}.start", j)
                try:
                    record = await trial(j, question(public, k, a), cloud)
                    write(OUT / f"{i}.json", dict(record, job=j))
                    if i % 50 == 0:
                        print("closed", i, flush=True)
                except Exception as exc:  # noqa: BLE001 - prevent further spending
                    cloud.stop = True
                    print("Stop", type(exc).__name__, flush=True)

        await asyncio.gather(*(worker() for _ in range(7)))
        if cloud.stop:
            raise SystemExit("Stopped before scoring")


def raw(i):
    return json.loads((OUT / f"{i}.json").read_bytes())


def seal():
    records = []
    for i, job in enumerate(design()["jobs"]):
        r = raw(i)
        valid(
            r["job"] == job and sha(r.pop("source").encode()) == r["digest"],
            "collection",
        )
        records.append(r)
    write(HERE / "receipts.json", records)
    write(HERE / "seal.json", {"collection": sha(dump(records).encode())})


async def grade():
    records = read("receipts.json")
    valid(sha(dump(records).encode()) == read("seal.json")["collection"], "seal")
    public = read("../contrast_fork/public.json")
    audit = read("../contrast_fork/audit.json")
    results = {}
    limit = asyncio.Semaphore(3)

    async def one(k, h, src):
        async with limit:
            s, p = await check(k, "solve", src, decode(public[k]["tests"]))
            t, v = await check(k, "solve", src, decode(audit[k]))
            results.setdefault(k, {})[h] = {"status": [s, t], "public": p, "held": v}

    selected = {}
    for i, r in enumerate(records):
        if not all(r["passed"]):
            continue
        k = r["job"][0]
        src = raw(i)["source"]
        h = sha(src.encode())
        valid(h == r["digest"], "source")
        selected[k, h] = src
    await asyncio.gather(*(one(k, h, s) for (k, h), s in selected.items()))
    write(HERE / "grades.json", results)


if __name__ == "__main__":
    if sys.argv[1:] == ["plan"]:
        write(HERE / "plan.json", design())
    elif sys.argv[1:] == ["collect"]:
        asyncio.run(run())
    elif sys.argv[1:] == ["seal"]:
        seal()
    elif sys.argv[1:] == ["grade"]:
        asyncio.run(grade())
    else:
        raise SystemExit("plan, collect, seal or grade")
