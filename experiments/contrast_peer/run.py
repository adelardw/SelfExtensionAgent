"""A fork at public rejection. Canonical and withheld outputs never enter the caller."""

import asyncio
import json
import random
import sys
import time
from pathlib import Path
import httpx
from src.llm.llm import api_key
from src.security.sensitive import guard_text
from experiments.swarm_validation import cloud
from experiments.contrast_repair.dataset import check, decode
from experiments.contrast_repair.run import base
from .cohort import HERE, g, score
from .policy import assignment

CALLS = HERE / "calls"
BLOCKS = HERE / "blocks"
RESERVE = 1_500_000
STOP = 1_650_000_000


def order(data):
    keys = sorted(data)
    random.Random(603851).shuffle(keys)
    return keys


def plan(data):
    score.require_integrity()
    files = [
        HERE / s
        for s in (
            "cohort.py",
            "protocol.md",
            "run.py",
            "policy.py",
            "audit.py",
            "control.json",
            "public.json",
        )
    ]
    files += [
        HERE.parent / s
        for s in (
            "swarm_validation/cloud.py",
            "contrast/generate.py",
            "contrast/score.py",
            "contrast_repair/dataset.py",
            "contrast_repair/run.py",
        )
    ]
    design = dict(
        models=cloud.MODELS,
        limits=g.LIMITS,
        cap=STOP,
        order=order(data),
        runtime=base.F(base.core.source_hashes()),
        files={str(f.relative_to(HERE.parent)): g.sha(f.read_bytes()) for f in files},
    )
    return json.loads(json.dumps(design))


def digest(msg):
    return g.sha(json.dumps(msg).encode())


def debit(row):
    u = row["usage"]
    if u["status"] != "ok":
        return RESERVE
    value = round(u["usd"] * 1e9)
    if not 0 <= value <= RESERVE:
        raise RuntimeError("cost")
    return value


async def run(data):
    key = api_key()
    if not key or not key.startswith("sk-or-"):
        raise ValueError("OpenRouter key")
    cloud.LIMITS.update(g.LIMITS)
    CALLS.mkdir(exist_ok=True)
    BLOCKS.mkdir(exist_ok=True)
    if list(CALLS.glob("*.pending")):
        raise ValueError("outstanding physical call")
    spent = sum(debit(json.loads(p.read_bytes())) for p in CALLS.glob("*.json"))
    lock = asyncio.Lock()
    times = {m: 0 for m in g.MODELS}
    pace = {m: asyncio.Lock() for m in g.MODELS}
    pause = {m: 0 for m in g.MODELS}

    async def ask(client, k, m, msg):
        nonlocal spent
        guard_text(json.dumps(msg))
        id = k + "-" + m + "-" + digest(msg)
        path = CALLS / (id + ".json")
        if path.exists():
            return json.loads(path.read_bytes())
        async with pace[m]:
            interval = 1.32 if m == "q9" else 0.42
            await asyncio.sleep(
                max(0, max(pause[m], times[m] + interval) - time.monotonic())
            )
            times[m] = time.monotonic()
        async with lock:
            if spent + RESERVE > STOP:
                raise RuntimeError("E budget")
            spent += RESERVE
            pending = path.with_suffix(".pending")
            pending.touch(exist_ok=False)
        meter = cloud.Meter(client, m)
        source = ""
        try:
            async with asyncio.timeout(g.LIMITS["seconds"]):
                ans = await meter.ask(msg, [g.TOOL])
            calls = ans.tool_calls
            if len(calls) == 1 and calls[0]["name"] == "submit":
                raw = calls[0]["args"].get("source")
                if type(raw) is str and len(raw.encode()) <= 16000:
                    source = raw
        except (cloud.Halt, TimeoutError):
            pass
        usage = (
            meter.calls[0]
            if meter.calls
            else dict(status=meter.failure or "unavailable", tokens=0, usd=0)
        )
        usage.pop("starts", None)
        if usage["status"] in ("timeout", "pending"):
            usage["status"] = "uncertain"
        row = dict(task=k, model=m, request=digest(msg), source=source, usage=usage)
        g.write(path, row)
        pending.unlink()
        if usage["status"] == "http429":
            pause[m] = time.monotonic() + 15
        if usage["status"] in ("http401", "http402", "http403", "accounting"):
            raise RuntimeError("stop " + usage["status"])
        spent += debit(row) - RESERVE
        return row

    async def block(client, k, m):
        path = BLOCKS / f"{k}-{m}.json"
        if path.exists():
            return
        d = data[k]
        head = g.message(dict(prompt=d["prompt"], entry_point=d["fn"]), 0)
        first = await ask(client, k, m, head)
        tests = decode(d["tests"])
        status, passed = await check(k, d["fn"], first["source"], tests)
        spec = assignment(k, d, status, passed, first["source"])
        requests = {a: digest(msg) for a, msg in spec.items()} if spec else {}
        distinct = list(dict.fromkeys(requests.values()))
        random.Random("H5/" + k + m).shuffle(distinct)
        gate = dict(
            task=k,
            model=m,
            seed=digest(head),
            status=status,
            passed=passed,
            requests=requests,
            order=distinct,
        )
        frozen = path.with_suffix(".gate")
        if not frozen.exists():
            g.write(frozen, gate)
        elif json.loads(frozen.read_bytes()) != gate:
            raise RuntimeError("public precheck drift")
        results = {}
        for h in distinct:
            msg = next(v for v in spec.values() if digest(v) == h)
            r = await ask(client, k, m, msg)
            st, flags = await check(k, d["fn"], r["source"], tests)
            results[h] = dict(status=st, passed=flags)
        g.write(path, dict(gate=gate, results=results))
        n = len(list(BLOCKS.glob("*.json")))
        if n % 25 == 0:
            print("completed", n, "reserved or spent", spent / 1e9, flush=True)

    async with httpx.AsyncClient(
        headers={"Authorization": "Bearer " + key}, timeout=40, trust_env=False
    ) as client:

        async def drain(m, q):
            while not q.empty():
                await block(client, q.get_nowait(), m)

        qs = {m: asyncio.Queue() for m in g.MODELS}
        for k in order(data):
            for q in qs.values():
                q.put_nowait(k)
        await asyncio.gather(*(drain(m, qs[m]) for m in g.MODELS for _ in range(2)))
    print("accounted ceiling", spent / 1e9)


if __name__ == "__main__":
    data = json.loads((HERE / "public.json").read_bytes())
    design = plan(data)
    manifest = HERE / "plan.json"
    if sys.argv[1:] == ["lock"]:
        g.write(manifest, design)
    elif sys.argv[1:] == ["live"] and design == json.loads(manifest.read_bytes()):
        asyncio.run(run(data))
    else:
        raise ValueError("not a locked run")
