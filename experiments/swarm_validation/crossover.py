"""Crossed recipients, with imported logged states charged as context only."""

import argparse
import asyncio
import json
import random
from pathlib import Path

import httpx

from . import adder, return_trial
from .choice import ChoiceMeter
from .return_trial import load
from .run import LIMITS, MODELS, digest, save

OUT = adder.OUT / "cross"
CHANNELS = ("none", "best", "all")
REPEATS = 3


def jobs():
    return [
        (s, c, m, i, a)
        for s in MODELS
        for c in adder.CAPS
        if return_trial.fork(s, c)
        for m in MODELS
        for i in range(REPEATS)
        for a in CHANNELS
    ]


def context(net, s, c, a):
    tape, _, options, _, msg = return_trial.assignment(net, s, c, "returned")
    data = json.loads(msg[-1]["content"])
    best = adder.result(net, c, tape)["best"]
    if a == "best":
        data["observed"] = [adder.metrics(net, best)] if best else []
    elif a == "none":
        data["observed"] = []
    msg[-1]["content"] = json.dumps(data)
    return tape, options, msg


def freeze(folder):
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "plan.json"
    serial = (
        json.dumps(
            {
                "jobs": jobs(),
                "drivers": {
                    k: digest(Path(__file__).parent / k)
                    for k in (
                        "cloud.py",
                        "choice.py",
                        "adder.py",
                        "crossover.py",
                        "return_trial.py",
                    )
                },
                "parent": digest(return_trial.OUT / "plan.json"),
                "models": MODELS,
                "limits": LIMITS,
                "metric": "Same 11 logged seven-probe states to both recipients. One fresh call each, 3 repeats, three packets (none, best feasible novel, all). Failure keeps incumbent. Analyze paired differences in final depth grouped by origin and cap. Post-hoc diagnostic. No full model swap mid-run.",
            },
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )
    if file.exists() and file.read_text() != serial:
        raise ValueError("Frozen experiment changed")
    if not file.exists():
        file.write_text(serial)
    return digest(file)


async def live(folder):
    from src.llm.llm import api_key

    plan = freeze(folder)
    net = load(adder.OUT / "networks.json")["results"]
    sem = asyncio.Semaphore(6)
    async with httpx.AsyncClient(
        headers={"Authorization": "Bearer " + api_key()}, trust_env=False, timeout=40
    ) as client:

        async def launch(s, c, m, i, a):
            file = folder / f"{s}-{c}-{m}-{i}-{a}.json"
            if file.exists():
                if load(file)["plan"] != plan:
                    raise ValueError(file.name)
                return
            async with sem:
                tape, opts, msg = context(net, s, c, a)
                meter = ChoiceMeter(client, m)
                try:
                    async with asyncio.timeout(45):
                        await meter.ask(msg, [])
                except (TimeoutError, adder.Halt) as e:
                    meter.failure = meter.failure or type(e).__name__
                call = meter.calls[0]
                x = call.get("starts")
                last = opts[x[0]] if x is not None and not meter.failure else None
                result = adder.result(net, c, [*tape, {"id": last}])
                row = {
                    "origin": s,
                    "model": m,
                    "cap": c,
                    "arm": a,
                    "repeat": i,
                    "call": call,
                    "id": last,
                    "plan": plan,
                    "failure": meter.failure,
                    "result": result,
                }
                save(file, row)
                print(file.stem, result["depth"], meter.failure, flush=True)

        order = jobs()
        random.Random(9386).shuffle(order)
        await asyncio.gather(*(launch(*x) for x in order))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    print(freeze(args.out), len(jobs()))
    if args.live:
        asyncio.run(live(args.out))
