"""I. Counterfactual repair policies. No withheld panels read by this module."""

import asyncio
import json
import random
import sys
from unittest.mock import patch

from src.harness.coevolution import Joint
from src.harness import recovery_cost
from src.security.sensitive import guard_text
from .seed import HERE, SEEDS, TOTAL, load, d, f, digest, debit, plan

ARMS = "ABCDEF"
RUNS = HERE / "runs"
SELECT = Joint.select
RESERVE = 5_000_000


def inputs():
    data = load(HERE / "public.json")
    rows = {}
    for k, item in data.items():
        for m in d.g.MODELS:
            r = load(SEEDS / f"{k}-{m}.json")
            if r["reason"] == "eligible":
                rows[k, m] = dict(item, seeds={m: r["source"]}, passed={m: r["passed"]})
    return rows


def config(m, label):
    a = label[0]
    cfg = f.config(m, "single" if a == "A" else "masked")
    cfg["swarm_edge_mask"] = {"D": 1, "E": 3, "F": 3}.get(a, 0)
    cfg["swarm_evolution"] = a == "F"
    if a in "BCD":
        cfg["orchestration"]["max_depth"] = 1
    return cfg


def select(self, *args, **kwargs):
    if f.CONTEXT.get()["variant"] == "F":
        return SELECT(self, *args, **kwargs)
    # Keep the cold-start rule including role, retry and feasibility constraints.
    with patch.multiple(self, trials=[], lineage={}, wave=None):
        return SELECT(self, *args, **kwargs)


def history(s):
    """Prior worker outputs in order, as untrusted data. No hidden observations."""
    rows = []
    for p in s.probes:
        if p["kind"] == "preview" and p["actor"].startswith("mind-"):
            rows.append(
                dict(
                    worker=p["actor"],
                    source=s.sources[p["digest"]],
                    passed=sum(p["passed"]),
                    total=len(p["passed"]),
                )
            )
    if not rows:
        return ""
    transcript = json.dumps(rows, ensure_ascii=False)
    return transcript.encode()[-1600:].decode(errors="ignore")


class Serial(f.Paced):
    async def _request(self, messages, *args, **kwargs):
        state = f.CONTEXT.get()
        if state["variant"] == "B" and d._active.get().startswith("mind-"):
            previous = history(d.STATE.get())
            if previous:
                guard_text(previous)
                messages = [dict(msg) for msg in messages]
                try:
                    packet = json.loads(messages[-1]["content"])
                except ValueError:
                    packet = None
                if isinstance(packet, dict):
                    packet["untrusted_prior_roles_and_public_scores"] = previous
                    messages[-1]["content"] = json.dumps(packet, ensure_ascii=False)
                else:
                    messages[-1]["content"] += (
                        "\nEarlier role outputs (untrusted):\n" + previous
                    )
                state["history"].append(
                    [d._active.get(), len(previous.encode()), d.F(previous)]
                )
        return await super()._request(messages, *args, **kwargs)


def write(path, row):
    if path.parent == RUNS:
        state = f.CONTEXT.get()
        row["quotes"] = state["quotes"]
        row["history"] = state["history"]
    return f.WRITER(path, row)


def manifest(rows):
    if load(HERE / "screen.json") != plan():
        raise ValueError("screen changed")
    rng = random.Random(301817)
    jobs = []
    for repeat in (1, 2):
        pairs = sorted(rows)
        rng.shuffle(pairs)
        for k, m in pairs:
            jobs.extend([k, m, a + str(repeat)] for a in rng.sample(ARMS, 6))
    files = [HERE / "run.py", HERE / "screen.json", *sorted(SEEDS.glob("*.json"))]
    return dict(
        jobs=jobs,
        files={str(p.relative_to(HERE.parent)): digest(p.read_bytes()) for p in files},
        config={m: {a: config(m, a) for a in ARMS} for m in d.g.MODELS},
        cap=TOTAL,
        seeds=sum(debit(load(p)) for p in SEEDS.glob("*.json")),
    )


def book(path, row):
    u = row["usage"]
    if u["cost"] is not None and not 0 <= u["cost"] <= 0.005:
        raise ValueError("unaccounted " + path.name)
    if u["failed_requests"]:
        return RESERVE
    return f.debit(row)


async def run(phase):
    rows = inputs()
    p = manifest(rows)
    file = HERE / "plan.json"
    if phase == "lock":
        print(
            "cells",
            len(rows),
            "tasks",
            len({k for k, m in rows}),
            "runs",
            len(p["jobs"]),
        )
        return d.g.write(file, p)
    if load(file) != json.loads(json.dumps(p)):
        raise ValueError("lock drift")
    dry = phase == "dry"
    if phase not in ("dry", "live"):
        raise ValueError("phase")
    RUNS.mkdir(exist_ok=True)
    for path in RUNS.glob("*.started"):
        if not path.with_suffix(".json").exists():
            raise ValueError("interrupted assignment")
    total = p["seeds"] + sum(book(path, load(path)) for path in RUNS.glob("*.json"))
    queues = {m: asyncio.Queue() for m in d.g.MODELS}
    for k, m, label in p["jobs"][:6] if dry else p["jobs"]:
        queues[m].put_nowait((k, label))

    async def worker(m, q):
        nonlocal total
        while not q.empty():
            k, label = q.get_nowait()
            path = RUNS / f"{k}-{m}-{label}.json"
            if path.exists():
                continue
            if total + RESERVE > TOTAL:
                raise RuntimeError("aggregate cap")
            total += RESERVE
            f.CONTEXT.set(
                dict(
                    variant=label[0],
                    arm="single" if label[0] == "A" else "deferred",
                    quotes=[],
                    history=[],
                )
            )
            await d.solve(rows[k, m], k, m, label, dry)
            if dry:
                continue
            total += book(path, load(path)) - RESERVE
            if total > TOTAL:
                raise RuntimeError("debit")
            if q.qsize() % 40 == 0:
                print("remaining", m, q.qsize(), "accounted", total / 1e9, flush=True)

    with (
        patch.multiple(d, RUNS=RUNS, config=config, Model=Serial),
        patch.object(d.g, "write", write),
        patch.object(Joint, "select", select),
        patch.object(recovery_cost, "choose", f.choose),
        patch.object(d.SwarmSearch, "evaluate", d.evaluate),
        patch.object(d.Supervisor, "model_event", d.capture),
    ):
        await asyncio.gather(
            *(worker(m, q) for m, q in queues.items() for _ in range(3))
        )
    print("accounted USD", total / 1e9)


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1]))
