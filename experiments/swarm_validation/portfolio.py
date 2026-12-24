"""Paired finite-search portfolios. Anonymous choice of one verified edge per call."""

import argparse
import asyncio
import hashlib
import json
import random
import time
from pathlib import Path
from unittest.mock import patch

import httpx

from .cloud import LIMITS, MODELS, SUBMIT, Halt, Meter
from .frontier import frontier
from .run import digest, save
from .tasks import SPECS, build, replay

HERE = Path(__file__).parent
OUT = HERE / "portfolio"
ARMS = ("greedy", "single", "separate", "relay", "tree", "mesh", "adaptive")
GUIDE = """Choose one issue bundle for the next cycle. Rows are [port,latency,predecessors].
Each cycle issues exactly width distinct ports, all dependencies must finish before use.
The available bundles are numbered starting at zero. Prefer scarce ports and critical dependencies.
Call submit once with starts=[index] where index is one integer selecting a bundle. No prose."""
NEW = {
    f"g{i:02d}": (
        7003 + 223 * i,
        2 + i % 2,
        5 + i % 4,
        1 + i % 2,
        [0.08, 0.14, 0.12][i % 3],
    )
    for i in range(12)
}


def instances():
    for key in SPECS:
        yield key, build(key)[0]
    for key, spec in NEW.items():
        with patch.dict(SPECS, {key: spec}):
            task, ref = build(key)
            if not replay(task, ref):
                raise ValueError(key)
            yield key, task


def freeze(folder):
    folder.mkdir(exist_ok=True, parents=True)
    data = {
        "tasks": dict(instances()),
        "models": MODELS,
        "limits": LIMITS,
        "arms": ARMS,
        "seed": 6548,
        "hash": {
            name: digest(HERE / name)
            for name in (
                "tasks.py",
                "run.py",
                "cloud.py",
                "portfolio.py",
                "frontier.py",
            )
        },
        "metric": "completed verified schedule within 8 choices. Every forced step is automatic, dead ends are branch-specific. Shared first choice. One slot. No retries for malformed selections.",
    }
    path = folder / "plan.json"
    serial = json.dumps(data, sort_keys=True, indent=2) + "\n"
    if path.exists() and path.read_text() != serial:
        raise ValueError("Different plan")
    path.write_text(serial)
    return digest(path)


def expand(task, prefix):
    """Stop at a true choice, a dead end or an independently certified solution."""
    while True:
        final, moves = frontier(task, prefix)
        if len(moves) != 1:
            return prefix, final, moves
        prefix = prefix + (moves[0],)


def menu(moves):
    return [list(m) for m in moves[:64]]


def packet(task, prefix, moves):
    return [
        {"role": "system", "content": GUIDE},
        {
            "role": "user",
            "content": json.dumps(
                {"task": task, "issued": prefix, "choices": menu(moves)}
            ),
        },
    ]


def select(starts, moves):
    return (
        starts[0]
        if starts and len(starts) == 1 and 0 <= starts[0] < len(moves[:64])
        else None
    )


def reduce_dead(task, dead):
    # Bottom-up nogood propagation. Merely sampled and truncated menus do not prove a dead end.
    changed = True
    while changed:
        changed = False
        for p in list(dead):
            if not p or p[:-1] in dead:
                continue
            _, options = frontier(task, p[:-1])
            if all(p[:-1] + (o,) in dead for o in options):
                dead.add(p[:-1])
                changed = True


class Stream:
    def __init__(self):
        self.prefix = ()
        self.owner = {}
        self.dead = set()

    def next(self, task):
        while self.prefix and self.prefix in self.dead:
            self.prefix = self.prefix[:-1]
        while True:
            final, moves = frontier(task, self.prefix)
            if final is not None:
                return final, []
            if len(moves) != 1:
                return final, [m for m in moves if self.prefix + (m,) not in self.dead]
            self.prefix += (moves[0],)


async def solve(meter, task, arm, tape, shared):
    groups = 1 if arm in {"single", "greedy"} else 2
    lanes = [Stream() for _ in range(groups)]
    relay = arm in {"relay", "mesh", "adaptive"}
    vertical = arm in {"tree", "mesh", "adaptive"}
    # Both role and independence of a lane are explicit interventions.
    for step in range(LIMITS["calls"]):
        # Adaptive follows one path until a contradiction. A new lane
        # can then consume all certified exclusions without copying guesses.
        g = (
            (
                1 - tape[-1]["lane"]
                if tape[-1]["dead"] or tape[-1]["choice"] is None
                else tape[-1]["lane"]
            )
            if arm == "adaptive" and step
            else step % groups
        )
        lane = lanes[g]
        cross = []
        if relay:
            other = lanes[1 - g]
            novel = other.dead - lane.dead
            if novel:
                cross = sorted(novel)
                lane.dead.update(novel)
                reduce_dead(task, lane.dead)
        final, moves = lane.next(task)
        if final is not None:
            return final
        if not moves:
            raise ValueError("Exhausted feasible instance")
        pre = lane.prefix
        parent = next(
            (
                lane.owner[p]
                for i in range(len(pre), 0, -1)
                if (p := pre[:i]) in lane.owner
            ),
            "main",
        )
        actor = f"node{step}" if vertical else ("main" if groups == 1 else f"lane{g}")
        msg = packet(task, pre, moves)
        if vertical and parent != "main":
            # Parent exports only the boundary values needed by the next node.
            ends = {
                i: t + task["rows"][i][1]
                for t, bundle in enumerate(pre)
                for i in bundle
            }
            packet_boundary = {
                str(i): max([0] + [ends.get(j, 0) for j in row[2]])
                for i, row in enumerate(task["rows"])
                if i not in ends
            }
            msg[-1]["content"] += (
                f" Parent reports earliest releases from issued predecessors {packet_boundary}."
            )
            msg[-1]["content"] += (
                f" Your parent delegated this prefix. Check remaining port capacity before choosing. Depth {len(pre)}."
            )
        if arm == "greedy":
            choice = 0
        else:
            if step == 0:
                meter.calls.append(shared["call"])
            else:
                await meter.ask(msg, [SUBMIT])
            choice = select(meter.calls[-1]["starts"], moves)
        row = {
            "actor": actor,
            "parent": parent if vertical else None,
            "lane": g,
            "prefix": pre,
            "choice": choice,
            "menu": menu(moves),
            "received": cross,
            "dead": False,
            "terminal": False,
            "request": hashlib.sha256(json.dumps(msg).encode()).hexdigest(),
            "up": [],
        }
        tape.append(row)
        if choice is None:
            continue
        lane.prefix += (moves[choice],)
        lane.owner[lane.prefix] = actor
        final, left = lane.next(task)
        if vertical and (final is not None or not left):
            row["up"] = [
                lane.owner[q]
                for k in range(len(pre), 0, -1)
                if (q := pre[:k]) in lane.owner
            ] + ["main"]
        if final is not None:
            row["terminal"] = True
            return final
        if not left:
            row["dead"] = lane.prefix
            lane.dead.add(lane.prefix)
            reduce_dead(task, lane.dead)
    return None


async def run(folder, live):
    from src.llm.llm import api_key

    plan = freeze(folder)
    tasks = dict(instances())
    sem = asyncio.Semaphore(6)
    async with httpx.AsyncClient(
        headers={"Authorization": "Bearer " + api_key()} if live else {},
        trust_env=False,
        timeout=40,
    ) as client:

        async def launch(model, name, arm, shared=None):
            path = folder / f"{model}-{name}-{arm}.json"
            if path.exists():
                data = json.loads(path.read_text())
                if data["plan"] != plan:
                    raise ValueError(path.name)
                return data
            async with sem:
                task = tasks[name]
                meter = Meter(client, model)
                tape = []
                answer = None
                prefix = shared["seconds"] if shared else 0
                try:
                    async with asyncio.timeout(LIMITS["seconds"] - prefix):
                        if arm == "prefix":
                            p, answer, moves = expand(task, ())
                            if answer is None:
                                await meter.ask(packet(task, p, moves), [SUBMIT])
                        elif shared and shared["failure"]:
                            meter.failure = "prefix"
                        else:
                            answer = await solve(meter, task, arm, tape, shared)
                except (TimeoutError, Halt) as e:
                    meter.failure = meter.failure or type(e).__name__
                elapsed = round(time.monotonic() - meter.start + prefix, 4)
                row = {
                    "model": model,
                    "name": name,
                    "arm": arm,
                    "plan": plan,
                    "calls": meter.calls,
                    "seconds": elapsed,
                    "tape": tape,
                    "answer": answer,
                    "ok": not meter.failure
                    and replay(task, answer)
                    and elapsed <= LIMITS["seconds"],
                    "failure": meter.failure,
                }
                if arm == "prefix":
                    row["call"] = meter.calls[0] if meter.calls else None
                save(path, row)
                print(
                    model, name, arm, row["ok"], len(tape), row["failure"], flush=True
                )
                return row

        if not live:
            return
        keys = [(m, t) for t in tasks for m in MODELS]
        roots = await asyncio.gather(*(launch(m, t, "prefix") for m, t in keys))
        work = [
            (m, t, a, None if a == "greedy" else root)
            for (m, t), root in zip(keys, roots, strict=True)
            for a in ARMS
        ]
        random.Random(6548).shuffle(work)
        await asyncio.gather(*(launch(*x) for x in work))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    asyncio.run(run(args.out, args.live))
