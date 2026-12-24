"""Generate once on public inputs only. Seal the executable rejection cohort."""

import asyncio
import json
import random
import sys
import time
from pathlib import Path

import httpx
from src.llm.llm import api_key
from src.security.sensitive import guard_text
from experiments.contrast_admission import run as f
from experiments.contrast_repair.dataset import check, decode
from experiments.swarm_validation import cloud
from .cohort import HERE, digest, PIN

d = f.d
SEEDS = HERE / "seeds"
TOTAL = 900_000_000
RESERVE = 1_500_000


def load(file):
    return json.loads(file.read_bytes())


def plan():
    d.score.require_integrity()
    tasks = sorted(load(HERE / "public.json"))
    assert len(tasks) == 71
    random.Random(27361).shuffle(tasks)
    paths = [
        HERE / name for name in ("public.json", "protocol.md", "cohort.py", "seed.py")
    ]
    paths += [Path(mod.__file__) for mod in (d.g, cloud, d.score, d, f)]
    paths += [d.HERE / "dataset.py"]
    return json.loads(
        json.dumps(
            dict(
                order=tasks,
                models=cloud.MODELS,
                release=PIN,
                runtime=d.F(d.base.core.source_hashes()),
                cap=TOTAL,
                limits=d.g.LIMITS,
                files={
                    str(p.relative_to(HERE.parent)): digest(p.read_bytes())
                    for p in paths
                },
            )
        )
    )


def debit(row):
    u = row["usage"]
    if u["status"] != "ok":
        return RESERVE
    value = round(u["usd"] * 1e9)
    if not 0 <= value <= RESERVE:
        raise ValueError("seed billing")
    return value


async def generate():
    data = load(HERE / "public.json")
    design = load(HERE / "screen.json")
    if design != plan() or len(data) * len(cloud.MODELS) * RESERVE > TOTAL:
        raise ValueError("screen lock")
    key = api_key()
    if not key or not key.startswith("sk-or-"):
        raise ValueError("OpenRouter")
    cloud.LIMITS.update(d.g.LIMITS)
    SEEDS.mkdir(exist_ok=True)
    if list(SEEDS.glob("*.pending")):
        raise ValueError("interrupted seed")
    times = {m: 0 for m in cloud.MODELS}
    locks = {m: asyncio.Lock() for m in times}

    async def work(m, queue, client):
        while not queue.empty():
            k = queue.get_nowait()
            dest = SEEDS / f"{k}-{m}.json"
            if dest.exists():
                continue
            v = data[k]
            msg = d.g.message(dict(prompt=v["prompt"], entry_point=v["fn"]), 0)
            guard_text(json.dumps(msg))
            async with locks[m]:
                await asyncio.sleep(max(0, times[m] - time.monotonic()))
                times[m] = time.monotonic() + (1.45 if m == "q9" else 0.50)
            pending = dest.with_suffix(".pending")
            pending.touch(exist_ok=False)
            meter = cloud.Meter(client, m)
            source = ""
            try:
                async with asyncio.timeout(d.g.LIMITS["seconds"]):
                    ans = await meter.ask(msg, [d.g.TOOL])
                if len(ans.tool_calls) == 1 and ans.tool_calls[0]["name"] == "submit":
                    value = ans.tool_calls[0]["args"].get("source")
                    if isinstance(value, str) and len(value.encode()) <= 16000:
                        source = value
            except (TimeoutError, cloud.Halt):
                pass
            u = (
                meter.calls[0]
                if meter.calls
                else dict(status=meter.failure, tokens=0, usd=0)
            )
            u.pop("starts", None)
            status, passed = await check(k, v["fn"], source, decode(v["tests"]))
            info = dict(v, seeds={m: source}, passed={m: passed})
            reason = status
            if status == "checked":
                reason = "pass" if all(passed) else "eligible"
                if (
                    reason == "eligible"
                    and len(d.goal(k, m, info, d.examples(k, info)).encode()) > 6000
                ):
                    reason = "oversize"
            row = dict(
                task=k,
                model=m,
                source=source,
                request=d.F(msg),
                usage=u,
                reason=reason,
                passed=passed,
            )
            d.g.write(dest, row)
            pending.unlink()
            debit(row)
            if u["status"] == "http429":
                times[m] = time.monotonic() + 18
            if u["status"] in {
                "accounting",
                "http401",
                "http402",
                "http403",
                "http404",
            }:
                raise RuntimeError(u["status"])
            if queue.qsize() % 15 == 0:
                print(m, queue.qsize(), "remaining", flush=True)

    async with httpx.AsyncClient(
        headers={"Authorization": "Bearer " + key}, trust_env=False, timeout=40
    ) as client:
        queues = {m: asyncio.Queue() for m in times}
        for q in queues.values():
            for k in design["order"]:
                q.put_nowait(k)
        await asyncio.gather(
            *(work(m, q, client) for m, q in queues.items() for _ in range(2))
        )
    print(
        "seed accounting USD", sum(debit(load(p)) for p in SEEDS.glob("*.json")) / 1e9
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["lock"]:
        d.g.write(HERE / "screen.json", plan())
    elif sys.argv[1:] == ["live"]:
        asyncio.run(generate())
    else:
        raise ValueError("phase")
