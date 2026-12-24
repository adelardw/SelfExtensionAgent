"""Small fixed-topology mechanism test with costly truth hidden behind an eight-query oracle."""

import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import httpx

from .choice import ChoiceMeter
from .cloud import LIMITS, MODELS, Halt
from .rtl import DESIGNS, OUT, circuit, measure
from .run import digest, save

ARMS = ("single", "isolated", "horizontal", "vertical", "both")
PARENTS = (None, 0, 0, 1, 2, 1, 2, 0)
PEERS = {2: (1,), 4: (3,), 5: (4, 3), 6: (5, 4), 7: (5, 6)}
CAPS = (180, 200, 220, 240, 260, 280)
SYS = """Optimize a 32-bit adder. Minimize mapped gate depth subject to the gate count cap. Ties prefer fewer gates. Each choice buys ONE synthesis measurement. Correctness is checked independently. The best feasible design tried is retained. Designs are [block width, inter-block prefix topology, intra-block reduction, carry-select flag]. Each choice has an integer index. Measurements list [trial,design,gates,depth]. Use prior measurements when available. Choose an unexplored promising design by calling choose with its index. No explanation."""
FOLDER = OUT / "trial"


def metrics(net, i):
    v = net[str(i)]
    return [i, v["key"], v["gates"], v["depth"]]


def rank(net, i, cap):
    _, _, area, delay = metrics(net, i)
    return (area > cap, delay, area, i)


def freeze(folder):
    source = OUT / "networks.json"
    db = json.loads(source.read_text())
    if db["script"] != digest(OUT.parent / "rtl.py") or not db["negative_rejected"]:
        raise ValueError("unverified library")
    for i, design in enumerate(DESIGNS):
        row = db["results"][str(i)]
        if (
            row["sat"] is not True
            or tuple(row["key"]) != design
            or sum(row["kinds"].values()) != row["gates"]
        ):
            raise ValueError(i)
    spec = {
        "source": digest(source),
        "driver": digest(Path(__file__)),
        "arms": ARMS,
        "caps": CAPS,
        "models": MODELS,
        "limits": LIMITS,
        "parents": PARENTS,
        "horizontal": PEERS,
        "selection": "Shared root then 7 calls. All arms retain minimum depth within cap, tie by gates. Initial known ripple design available to everyone. No duplicate paid probes of the same index. Primary metric is depth regret vs exact enumeration. Same library, correlated caps, descriptive only.",
    }
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "plan.json"
    data = json.dumps(spec, sort_keys=True, indent=2) + "\n"
    if file.exists() and file.read_text() != data:
        raise ValueError("plan mismatch")
    if not file.exists():
        file.write_text(data)
    return digest(file), db["results"]


def request(net, cap, arm, step, log):
    used = {0} | {x["id"] for x in log}
    options = [i for i in range(len(DESIGNS)) if i not in used]
    edges = {}

    def add(source, kind):
        if log[source]["id"] is not None:
            edges[source] = kind

    if arm == "single":
        for i in range(step):
            add(i, "self")
    if arm in ("vertical", "both"):
        if step == 7:
            for i in range(7):
                add(i, "return")
        elif step:
            add(PARENTS[step], "down")
    if arm in ("horizontal", "both"):
        for i in PEERS.get(step, ()):
            if i not in edges:
                add(i, "peer")
    context = {
        "cap": cap,
        "baseline": metrics(net, 0),
        "observed": [metrics(net, log[i]["id"]) for i in edges],
        "choices": [[k, *DESIGNS[i]] for k, i in enumerate(options)],
    }
    return (
        options,
        edges,
        [
            {"role": "system", "content": SYS},
            {"role": "user", "content": json.dumps(context)},
        ],
    )


def step_result(net, cap, arm, tape, c):
    opts, edges, _ = request(net, cap, arm, len(tape), tape)
    index = c["starts"]
    chosen = opts[index[0]] if index is not None else None
    return {
        "id": chosen,
        "edges": [[k, v] for k, v in edges.items()],
        "metrics": metrics(net, chosen) if chosen is not None else None,
    }


def result(net, cap, tape):
    ids = [0] + [r["id"] for r in tape if r["id"] is not None]
    best = min(ids, key=lambda i: rank(net, i, cap))
    exact = min(range(len(DESIGNS)), key=lambda i: rank(net, i, cap))
    return {
        "best": best,
        "exact": exact,
        "depth": metrics(net, best)[3],
        "gates": metrics(net, best)[2],
        "regret": metrics(net, best)[3] - metrics(net, exact)[3],
    }


async def run(folder):
    from src.llm.llm import api_key

    plan, net = freeze(folder)
    sem = asyncio.Semaphore(5)
    async with httpx.AsyncClient(
        headers={"Authorization": "Bearer " + api_key()}, trust_env=False, timeout=40
    ) as client:

        async def launch(model, cap, arm, root=None):
            path = folder / f"{model}-{cap}-{arm}.json"
            if path.exists():
                old = json.loads(path.read_text())
                if old["plan"] != plan:
                    raise ValueError(path.name)
                return old
            async with sem:
                m = ChoiceMeter(client, model)
                tape = []
                start = time.monotonic()
                prefix = root["seconds"] if root else 0
                try:
                    async with asyncio.timeout(LIMITS["seconds"] - prefix):
                        if root:
                            m.calls = root["calls"].copy()
                            tape = root["tape"].copy()
                            if root["failure"]:
                                m.failure = "prefix"
                                raise Halt
                        for step in range(
                            len(tape), 1 if arm == "prefix" else LIMITS["calls"]
                        ):
                            _, _, msg = request(net, cap, arm, step, tape)
                            await m.ask(msg, [])
                            tape.append(step_result(net, cap, arm, tape, m.calls[-1]))
                except (TimeoutError, Halt) as e:
                    m.failure = m.failure or type(e).__name__
                row = {
                    "model": model,
                    "cap": cap,
                    "arm": arm,
                    "plan": plan,
                    "calls": m.calls,
                    "tape": tape,
                    "seconds": time.monotonic() - start + prefix,
                    "failure": m.failure,
                    "result": result(net, cap, tape if not m.failure else []),
                }
                save(path, row)
                print(model, cap, arm, row["result"], m.failure, flush=True)
                return row

        keys = [(m, c) for c in CAPS for m in MODELS]
        roots = await asyncio.gather(*(launch(m, c, "prefix") for m, c in keys))
        work = [
            (m, c, a, r) for (m, c), r in zip(keys, roots, strict=True) for a in ARMS
        ]
        random.Random(3491).shuffle(work)
        await asyncio.gather(*(launch(*x) for x in work))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=FOLDER)
    p.add_argument("--live", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    _, net = freeze(args.out)
    if args.live:
        asyncio.run(run(args.out))
    if args.verify:
        for i, design in enumerate(DESIGNS):
            if {**measure(circuit(design)), "key": list(design)} != net[str(i)]:
                raise ValueError(i)
        print("All 60 synthesized netlists verified")
