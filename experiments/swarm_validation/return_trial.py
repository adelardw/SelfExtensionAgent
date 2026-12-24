"""Intervene on only the upward measurement packet. Reuse 7/8 slots without new selection."""

import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import httpx

from . import adder
from .choice import ChoiceMeter
from .run import LIMITS, MODELS, digest, save

OUT = adder.OUT / "return"
ARMS = ("withheld", "returned")
REPEATS = 3


def load(file):
    return json.loads(file.read_text())


def fork(m, c):
    parent = load(adder.FOLDER / f"{m}-{c}-both.json")
    if len(parent["tape"]) < 7 or any(
        call["status"] != "ok" for call in parent["calls"][:7]
    ):
        return None
    return parent["tape"][:7], parent["calls"][:7]


def assignment(net, m, c, arm):
    tape, calls = fork(m, c)
    mode = "both" if arm == "returned" else "isolated"
    opts, edges, msg = adder.request(net, c, mode, 7, tape)
    return tape, calls, opts, edges, msg


def jobs():
    return [
        (m, c, i, a)
        for m in MODELS
        for c in adder.CAPS
        if fork(m, c)
        for i in range(REPEATS)
        for a in ARMS
    ]


def freeze(folder):
    folder.mkdir(exist_ok=True, parents=True)
    spec = {
        "jobs": jobs(),
        "drivers": {
            k: digest(Path(__file__).parent / k)
            for k in ("cloud.py", "choice.py", "adder.py")
        },
        "hash": digest(Path(__file__)),
        "parent": digest(adder.FOLDER / "plan.json"),
        "catalogue": digest(adder.OUT / "networks.json"),
        "states": {p.name: digest(p) for p in sorted(adder.FOLDER.glob("*-both.json"))},
        "metric": "All available seven-call states, mean paired reduction in final depth. Three fresh draws per arm per state. Same options, no prior final answer. Errors retain incumbent. Exploratory within one circuit family.",
    }
    file = folder / "plan.json"
    serial = json.dumps(spec, sort_keys=True, indent=2) + "\n"
    if file.exists() and file.read_text() != serial:
        raise ValueError("Frozen experiment changed")
    if not file.exists():
        file.write_text(serial)
    return digest(file)


async def live(folder):
    from src.llm.llm import api_key

    plan = freeze(folder)
    net = load(adder.OUT / "networks.json")["results"]
    sem = asyncio.Semaphore(4)
    async with httpx.AsyncClient(
        headers={"Authorization": "Bearer " + api_key()}, trust_env=False, timeout=40
    ) as client:

        async def launch(m, c, i, a):
            file = folder / f"{m}-{c}-{i}-{a}.json"
            if file.exists():
                if load(file)["plan"] != plan:
                    raise ValueError(file.name)
                return
            async with sem:
                tape, calls, opts, edges, msg = assignment(net, m, c, a)
                meter = ChoiceMeter(client, m)
                meter.calls = calls.copy()
                prefix_seconds = sum(x["ms"] for x in calls) / 1000
                t = time.monotonic()
                try:
                    async with asyncio.timeout(LIMITS["seconds"] - prefix_seconds):
                        await meter.ask(msg, [])
                except (TimeoutError, adder.Halt) as e:
                    meter.failure = meter.failure or type(e).__name__
                call = meter.calls[-1] if len(meter.calls) == 8 else None
                index = call.get("starts") if call else None
                last = (
                    opts[index[0]] if index is not None and not meter.failure else None
                )
                result = adder.result(net, c, [*tape, {"id": last}])
                row = {
                    "model": m,
                    "cap": c,
                    "arm": a,
                    "repeat": i,
                    "call": call,
                    "id": last,
                    "sources": list(edges),
                    "plan": plan,
                    "failure": meter.failure,
                    "seconds": time.monotonic() - t + prefix_seconds,
                    "result": result,
                }
                save(file, row)
                print(file.stem, result["depth"], meter.failure, flush=True)

        order = jobs()
        random.Random(16817).shuffle(order)
        await asyncio.gather(*(launch(*x) for x in order))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    print(freeze(args.out), len(jobs()))
    if args.live:
        asyncio.run(live(args.out))
