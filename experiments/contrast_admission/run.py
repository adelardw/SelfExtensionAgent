"""Experimental admission intervention. Stock hard checks, search and integration."""

import asyncio
import json
import random
import sys
import time
from contextvars import ContextVar
from unittest.mock import patch

from src.harness import recovery_cost
from .inputs import HERE, E, d, items

ARMS = ("single", "masked", "deferred", "relay")
RUNS = HERE / "runs"
CAP = 1_200_000_000
ORIGINAL = d.config
PRICE = recovery_cost.choose
WRITER = d.g.write
MODEL = d.Model
CONTEXT = ContextVar("admission")
PACE = {m: asyncio.Lock() for m in d.g.MODELS}
NEXT = {m: 0.0 for m in d.g.MODELS}


def config(m, a):
    c = ORIGINAL(m, "single" if a == "single" else "masked")
    if a == "relay":
        c["swarm_edge_mask"] = 1
    return c


def choose(record, room, funds, values, costs, *, stage):
    """Treat admission as the experimental factor. Never alter the feasibility set."""
    notes = []
    recommended = PRICE(
        lambda kind, **data: notes.append(data), room, funds, values, costs, stage=stage
    )
    event = notes[0]
    state = CONTEXT.get()
    first = stage == "wave" and not any(q["stage"] == "wave" for q in state["quotes"])
    enabled = state["arm"] in {"deferred", "relay"}
    selected = recommended
    if (
        first
        and enabled
        and recommended in {"repair", "independent"}
        and event["scores"].get("pair", 0) > 0
    ):
        selected = "pair"
    event.update(recommended=recommended, selected=selected)
    state["quotes"].append(event)
    record("recovery-choice", **event)
    return selected


def write(path, row):
    if path.parent == RUNS:
        row["quotes"] = CONTEXT.get()["quotes"]
    return WRITER(path, row)


class Paced(MODEL):
    async def _request(self, *args, **kwargs):
        s = d.STATE.get()
        m = s.m
        if not s.dry:
            async with PACE[m]:
                await asyncio.sleep(max(0, NEXT[m] - time.monotonic()))
                NEXT[m] = time.monotonic() + (1.45 if m == "q9" else 0.48)
        try:
            return await super()._request(*args, **kwargs)
        finally:
            if (self.provider_error or {}).get("status") == 429:
                NEXT[m] = time.monotonic() + 18


def manifest(data):
    d.score.require_integrity()
    rng = random.Random(85517)
    keys = sorted(data)
    rng.shuffle(keys)
    jobs = [[k, m, a] for k, m in keys for a in rng.sample(ARMS, 4)]
    files = [HERE / f for f in ("inputs.py", "run.py", "audit.py", "protocol.md")] + [
        E / "seal.json",
        d.HERE / "plan.json",
    ]
    for p in (E, d.HERE):
        prior = json.loads((p / "plan.json").read_bytes())
        for name, h in prior["files"].items():
            if d.g.sha((HERE.parent / name).read_bytes()) != h:
                raise ValueError("input drift")
    return json.loads(
        json.dumps(
            dict(
                jobs=jobs,
                files={
                    str(f.relative_to(HERE.parent)): d.g.sha(f.read_bytes())
                    for f in files
                },
                config={m: {a: config(m, a) for a in ARMS} for m in d.g.MODELS},
                cap=CAP,
                data={k + "-" + m: d.F(v) for (k, m), v in data.items()},
                runtime=d.F(d.base.core.source_hashes()),
            )
        )
    )


def debit(r):
    if (
        r["usage"]["cost"] is None
        or r["usage"]["cost_estimated"]
        or len(r["actors"]) != r["usage"]["calls"]
    ):
        return 5_000_000
    return round(r["usage"]["cost"] * 1e9)


async def main(mode):
    data = dict(items())
    p = manifest(data)
    file = HERE / "plan.json"
    if mode == "lock":
        return WRITER(file, p)
    dry = mode == "dry"
    if not dry and (mode != "live" or json.loads(file.read_bytes()) != p):
        raise ValueError("changed plan")
    RUNS.mkdir(exist_ok=True)
    total = 0
    for f in RUNS.glob("*.started"):
        if not f.with_suffix(".json").exists():
            raise RuntimeError("interrupted run")
    for f in RUNS.glob("*.json"):
        total += debit(json.loads(f.read_bytes()))

    async def worker(q):
        nonlocal total
        while not q.empty():
            k, m, arm = q.get_nowait()
            path = RUNS / f"{k}-{m}-{arm}.json"
            if path.exists() and not dry:
                continue
            if total + 5_000_000 > CAP:
                raise RuntimeError("aggregate cap")
            total += 5_000_000
            state = dict(arm=arm, quotes=[])
            CONTEXT.set(state)
            await d.solve(data[k, m], k, m, arm, dry)
            if dry:
                print(
                    arm,
                    [
                        (v["recommended"], v["selected"], v["scores"])
                        for v in state["quotes"]
                    ],
                )
                continue
            row = json.loads(path.read_bytes())
            total += debit(row) - 5_000_000
            if total > CAP:
                raise RuntimeError("debit")

    qs = {m: asyncio.Queue() for m in d.g.MODELS}
    for job in p["jobs"][:4] if dry else p["jobs"]:
        qs[job[1]].put_nowait(job)
    with (
        patch.object(d, "RUNS", RUNS),
        patch.object(d, "config", config),
        patch.object(d, "Model", Paced),
        patch.object(d.g, "write", write),
        patch.object(recovery_cost, "choose", choose),
        patch.object(d.SwarmSearch, "evaluate", d.evaluate),
        patch.object(d.Supervisor, "model_event", d.capture),
    ):
        await asyncio.gather(*(worker(q) for q in qs.values() for _ in range(2)))
    print("accounted ceiling", total / 1e9)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
