"""Chronological online selection, followed by a separately gated suffix audit."""

import argparse
import asyncio
import json
import random
from pathlib import Path
from unittest.mock import patch

from experiments.swarm_validation import cloud
from src.security.integrity import require_integrity

from . import generate as g
from . import replication, score

HERE = g.HERE
OUT = HERE / "prospective"
N = 50
LIMIT = 6 * N


def cohort():
    used = {
        k for k, _ in json.loads((replication.OUT / "plan.json").read_text())["jobs"]
    }
    with patch.object(replication, "N", len(used) + N):
        pool = replication.fresh()
    fresh = {k: v for k, v in pool.items() if k not in used}
    if len(fresh) != N:
        raise ValueError("assignment")
    return fresh


def design(data):
    jobs = [[k, m] for k in data for m in g.MODELS]
    random.Random(147121).shuffle(jobs)
    files = [
        Path(__file__),
        Path(cloud.__file__),
        HERE / "generate.py",
        HERE / "score.py",
        HERE / "replication.py",
        HERE / "prospective.md",
        replication.OUT / "plan.json",
        HERE / "exclude.json",
        HERE / "preflight.json",
    ]
    return json.loads(
        json.dumps(
            dict(
                jobs=jobs,
                limits=g.LIMITS,
                models=cloud.MODELS,
                sources=g.SOURCES,
                files={
                    str(p.relative_to(HERE.parent)): g.sha(p.read_bytes())
                    for p in files
                },
            )
        )
    )


async def run(action):
    require_integrity()
    data = cohort()
    original_limit = g.MAX_REQUESTS
    plan = design(data)
    if action == "freeze":
        OUT.mkdir(exist_ok=True)
        g.write(OUT / "plan.json", plan)
        return
    if json.loads((OUT / "plan.json").read_text()) != plan or LIMIT > original_limit:
        raise ValueError("plan")
    controls = OUT / "controls.json"
    if action == "control":
        results = {k: await score.task(k, r, g.MODELS, True) for k, r in data.items()}
        g.write(controls, results)
        return
    control = json.loads(controls.read_text())
    jobs = [(k, m) for k, m in plan["jobs"] if control[k]["control"] == ["ok", "ok"]]
    if action == "score":
        if not (OUT / "seal.json").exists():
            raise ValueError("no seal")
        with patch.object(score, "HERE", OUT):
            results = {
                k: await score.task(k, r, g.MODELS, False)
                for k, r in data.items()
                if control[k]["control"] == ["ok", "ok"]
            }
        g.write(OUT / "grades.json", results)
        return
    import httpx

    from src.llm.llm import api_key

    if action not in ("online", "suffix"):
        raise ValueError("unknown mode")
    token = api_key()
    if not token or not token.startswith("sk-or-"):
        raise RuntimeError("key")
    bank = OUT / "bank"
    bank.mkdir(exist_ok=True)
    records = OUT / "decisions"
    records.mkdir(exist_ok=True)
    seal = OUT / "seal.json"
    if (action == "suffix") != seal.exists():
        raise ValueError("chronology")
    cloud.LIMITS.update(g.LIMITS)
    if action == "suffix":
        expected = json.loads(seal.read_text())
        if len(expected) != len(jobs) or any(
            g.sha((records / k).read_bytes()) != v for k, v in expected.items()
        ):
            raise ValueError("seal drift")
    queue = asyncio.Queue()
    for pair in jobs:
        queue.put_nowait(pair)
    stop = asyncio.Event()

    async def request(client, k, m, role, path):
        if len(list(bank.iterdir())) >= LIMIT:
            raise RuntimeError("overrun")
        pending = path.with_suffix(".pending")
        pending.touch(exist_ok=False)
        meter = cloud.Meter(client, m)
        msg = g.message(data[k], role)
        source = ""
        try:
            async with asyncio.timeout(g.LIMITS["seconds"]):
                req = (await meter.ask(msg, [g.TOOL])).tool_calls
            if len(req) == 1 and req[0]["name"] == "submit":
                raw = req[0]["args"].get("source")
                if type(raw) is str and len(raw.encode()) <= 16000:
                    source = raw
        except (cloud.Halt, TimeoutError):
            stop.set()
            print("halt", meter.failure or "timeout", flush=True)
        usage = meter.calls[0] if meter.calls else {"status": meter.failure}
        usage.pop("starts", None)
        g.write(
            path,
            dict(
                task=k,
                model=m,
                role=role,
                source=source,
                stage=action,
                request=g.sha(json.dumps(msg).encode()),
                usage=usage,
            ),
        )
        pending.unlink()

    async def worker(client):
        while not queue.empty() and not stop.is_set():
            k, m = queue.get_nowait()
            decision = records / f"{k}-{m}.json"
            if action == "online" and decision.exists():
                continue
            r = data[k]
            if action == "online":
                public, _ = g.split(r)
                fn = r["entry_point"]
                status, truth = await score.execute(
                    r["prompt"] + r["canonical_solution"], fn, public
                )
                if status != "ok":
                    raise RuntimeError("reference drift")
            receipts = []
            winner = None
            for role in range(3):
                if stop.is_set():
                    return
                path = bank / f"{k}-{m}-{role}.json"
                if not path.exists():
                    await request(client, k, m, role, path)
                if action == "online":
                    row = json.loads(path.read_text())
                    status, out = await score.execute(row["source"], fn, public)
                    receipts.append([g.sha(path.read_bytes()), status])
                    if status == "ok" and out == truth:
                        winner = role
                        break
            if action == "online":
                g.write(decision, dict(winner=winner, receipts=receipts))
            if queue.qsize() % 20 == 0:
                print(action, "remaining", queue.qsize(), flush=True)

    async with httpx.AsyncClient(
        headers={"Authorization": "Bearer " + token}, trust_env=False, timeout=40
    ) as client:
        await asyncio.gather(*(worker(client) for _ in range(3)))
    if stop.is_set():
        raise RuntimeError("batch halted")
    if action == "online":
        g.write(seal, {p.name: g.sha(p.read_bytes()) for p in records.glob("*.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["freeze", "control", "online", "suffix", "score"]
    )
    asyncio.run(run(parser.parse_args().action))
