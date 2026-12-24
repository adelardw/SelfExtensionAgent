"""Diagnostic positive control. A finite black box, with a centralized comparator."""

import asyncio
import itertools
import json
import random
import sys
import time
from pathlib import Path

from pydantic import BaseModel, Field

from src.coding.model import OpenRouterModel

from . import run as r

DATA = r.ROOT / "channels"
ARMS = ("none", "parent", "peer", "auto", "central")
SYSTEM = """Recover the six independent routing choices of a black-box reference. Each position accepts exactly one of the strings 0, 1, 2. Output the six digits concatenated in field code. Indexing starts at 0. Probe A tries 000000. Probe B tries 111111. The parent draft is A. Its failure lists positions where A is wrong. The peer is B. peer_passes are positions B got right that A got wrong. preserve are positions A got right that B got wrong. Each probe checks every position. Infer choices consistent with all visible evidence. Use 0 for unresolved positions if possible, otherwise the smallest possible digit."""
CFG = {
    **r.CONFIG,
    "max_output_tokens": 400,
    "max_total_tokens": 4000,
    "max_cost_usd": 0.0008,
}


class Answer(BaseModel, extra="forbid"):
    code: str = Field(pattern="^[012]{6}$")


def design():
    rng = random.Random(155201)
    # A always wins the deterministic tie. Do not select on any model's output.
    pool = [
        "".join(x)
        for x in itertools.product("012", repeat=6)
        if x.count("0") == x.count("1") and set(x) == set("012")
    ]
    targets = rng.sample(pool, 10)
    jobs = []
    for j in range(len(targets)):
        for i in range(len(r.MODELS)):
            order = list(ARMS)
            rng.shuffle(order)
            jobs.append((j, i, order))
    rng.shuffle(jobs)
    return targets, jobs


async def packets(target):
    seeds = [
        {"source": d * 6, "failed": [i for i, t in enumerate(target) if t != d]}
        for d in "01"
    ]
    packet = await r.plan({"base_input": range(6)}, seeds)
    if sorted(packet) != ["parent", "peer"] or packet["parent"]["draft"] != "000000":
        raise ValueError("Missing or swapped probe")
    return {
        **{a: {k: v for k, v in packet.items() if a in (k, "auto")} for a in ARMS[:-1]},
        "central": {"failed_A": seeds[0]["failed"], "failed_B": seeds[1]["failed"]},
    }


async def query(m, packet):
    engine = OpenRouterModel({**CFG, "model": m})
    if engine.base != "https://openrouter.ai/api/v1":
        raise ValueError("provider")
    msg = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": json.dumps(packet)},
    ]
    start = time.monotonic()
    answer, error = "", ""
    try:
        answer = (
            await asyncio.wait_for(engine.bounded_call(msg, Answer, "low", 400), 50)
        ).code
    except Exception as exc:  # noqa: BLE001 - record all failures
        error = type(exc).__name__
    usage = engine.usage()
    return {
        "answer": answer,
        "error": error,
        "input": r.digest(msg),
        "seconds": round(time.monotonic() - start, 3),
        **{k: usage[k] for k in r.KEYS},
    }


async def main():
    targets, jobs = design()
    for x in targets:
        await packets(x)
    DATA.mkdir(exist_ok=True)
    manifest = {
        "tasks": targets,
        "jobs": jobs,
        "config": CFG,
        "models": r.MODELS,
        "code": r.manifest()["code"],
        "scripts": {
            **r.manifest()["scripts"],
            "channels": r.digest(Path(__file__).read_text()),
        },
        "criterion": "Exploratory positive control. All 20 paired blocks. Two fixed probes and one inference, exact string success within 60s. No substitutions. Central observes both raw failures.",
    }
    r.freeze(DATA / "manifest.json", manifest)
    if sys.argv[1:] == ["prepare"]:
        return
    if sys.argv[1:] != ["live", "--live"]:
        raise ValueError("prepare or live --live")
    sem = asyncio.Semaphore(5)

    async def block(j, i, order):
        async with sem:
            path = DATA / f"{j}-{i}.json"
            path.with_suffix(".started").touch(exist_ok=False)
            choices = await packets(targets[j])
            answers = {a: await query(r.MODELS[i], choices[a]) for a in order}
            r.freeze(path, answers)
            print(j, i, [a for a in order if answers[a]["error"]], flush=True)

    await asyncio.gather(*(block(*j) for j in jobs))


if __name__ == "__main__":
    asyncio.run(main())
