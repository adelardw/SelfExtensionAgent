"""Reconstruct one pre-treatment worker, then randomize source access and feedback."""

import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import httpx
from dotenv import dotenv_values

from experiments.contrast_feedback.run import (
    RAW,
    ROLES,
    CodingHarness,
    Lab,
    Meter,
    SessionControl,
    Supervisor,
    Turn,
    Workspace,
    require_integrity,
    retained,
)
from experiments.contrast_repair.dataset import check, decode
from experiments.project_compare.evaluate import validate

from .report import HERE, design, dump, load, sha, valid

OUT = RAW.with_name("contrast-return")
FOLLOW = "Fix the failed public examples. Preserve the correct behavior and generalize."


def write(dest, d):
    with dest.open("x") as f:
        f.write(dump(d))


def inputs(n):
    raw = json.loads((RAW / f"{n}.json").read_bytes())
    worker = raw["arms"]["D"][0]
    valid(
        sha(worker["source"].encode())
        == load("../contrast_feedback/receipts.json")[n]["arms"]["D"][0]["digest"],
        "changed proposal",
    )
    return worker


class Replay(Lab):
    async def run_mind(self, node):
        self.workspace(node)
        if node.id == "mind-1" and not node.generation:
            node.memory.summary = self.seed["source"][:500] or "No valid source"
            retained.retain(self, node)
            return self.seed["digest"]
        role = self.seed["role"]
        prompt = {
            "question": self.item,
            "focus": ROLES[role],
            "follow_up": FOLLOW,
            "earlier": {key: self.seed[key] for key in ("validation", "passed")},
        }
        if node.generation:
            prompt["earlier"]["source"] = self.seed["source"]
        if self.detail:
            msg = validate(SimpleNamespace(domain="swe", case=""), self.seed["source"])
            prompt["validator"] = (
                "This sandbox restricts even the standard library. Avoid sys, eval, I/O and unnecessary imports. "
                + (msg[:150] if msg else "Static gate passed. Review public results.")
            )
        row = {
            "actor": node.id,
            "reopen": bool(node.generation),
            "role": role,
            "fork": self.seed["digest"],
        }
        code = await self.scheduler.call(
            node, lambda: self.cloud.ask(self.endpoint, prompt, row)
        )
        validation, passed = await self.evaluate(
            self.key, "solve", code, decode(self.item["tests"])
        )
        row.update(
            source=code, digest=sha(code.encode()), validation=validation, passed=passed
        )
        self.records.append(row)
        return row["digest"]


async def trial(job, cloud, seed, item, k, m, evaluate=check):
    _n, a = job
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        directory = root / ".sea" / "coding" / "return"
        directory.mkdir(parents=True)
        c = SessionControl()
        c.execution = "auto"
        c.supervisor = Supervisor(directory, c, cloud, False)
        h = CodingHarness(
            root, model=cloud, config={"navigation": {"backend": "lexical"}}
        )
        h.control = c
        o = Replay(
            h,
            Workspace(root, directory, {}),
            c.supervisor,
            {
                "critic": {"enabled": False},
                "decision": {"max_calls": 0},
                "local_slots": 1,
                "cloud_slots": 1,
                "max_nodes": 3,
                "max_branches": 2,
                "root_delegation_min_observations": 0,
                "worker_source_bytes": 0,
            },
        )
        o.cloud = cloud
        o.seed = seed
        o.records = []
        o.item = item
        o.endpoint = m
        o.key = k
        o.evaluate = evaluate
        o.detail = a.endswith("1")
        parent = o.scheduler.nodes["main"]
        parent.task = item["property"] + " " + item["instructions"]
        try:

            async def dispatch(task):
                result = await o.dispatch(
                    Turn(
                        action="delegate",
                        task="Recommend a corrected Python function",
                        role="inspect",
                        branches=[{"mode": "inspect", "task": task}],
                    )
                )
                valid(result[0]["status"] == "done", "dispatch")

            await dispatch(ROLES[seed["role"]])
            if a.startswith("R"):
                await retained.resume(
                    o,
                    o.ws,
                    {"id": "mind-1", "memory": "summary", "instructions": FOLLOW},
                )
            else:
                await dispatch(FOLLOW)
            valid(len(o.records) == 1, "one call")
            return dict(o.records[0], job=job)
        finally:
            await o.close()


async def collect():
    require_integrity()
    valid(load("plan.json") == design(), "design")
    OUT.mkdir(exist_ok=False)
    key = dotenv_values(HERE.parents[1] / ".env")["OPEN_ROUTER_API_KEY"]
    public = load("../contrast_feedback/public.json")
    old = load("../contrast_feedback/receipts.json")
    jobs = asyncio.Queue()
    for i, job in enumerate(design()["jobs"]):
        jobs.put_nowait((i, job))
    async with httpx.AsyncClient(
        headers={"Authorization": "Bearer " + key}, timeout=48, follow_redirects=False
    ) as client:
        cloud = Meter(client)

        async def worker():
            while not cloud.stop and not jobs.empty():
                i, job = jobs.get_nowait()
                n, _a = job
                k, m, _ = old[n]["job"]
                write(OUT / f"{i}.start", job)
                try:
                    record = await trial(job, cloud, inputs(n), public[k], k, m)
                    write(OUT / f"{i}.json", record)
                    if i % 20 == 0:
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
    records = load("receipts.json")
    valid(sha(dump(records).encode()) == load("seal.json")["collection"], "seal")
    public = load("../contrast_feedback/public.json")
    audit = load("../contrast_feedback/audit.json")
    prior = load("../contrast_feedback/receipts.json")
    results = {}
    for i, r in enumerate(records):
        if not all(r["passed"]):
            continue
        k = prior[r["job"][0]]["job"][0]
        src = raw(i)["source"]
        h = sha(src.encode())
        valid(h == r["digest"], "source")
        if h in results.setdefault(k, {}):
            continue
        s, p = await check(k, "solve", src, decode(public[k]["tests"]))
        t, v = await check(k, "solve", src, decode(audit[k]))
        results[k][h] = {"status": [s, t], "public": p, "held": v}
    write(HERE / "grades.json", results)


if __name__ == "__main__":
    if sys.argv[1:] == ["plan"]:
        write(HERE / "plan.json", design())
    elif sys.argv[1:] == ["collect"]:
        asyncio.run(collect())
    elif sys.argv[1:] == ["seal"]:
        seal()
    elif sys.argv[1:] == ["grade"]:
        asyncio.run(grade())
    else:
        raise SystemExit("plan, collect, seal or grade")
