"""Fresh crossed trial. Route only at a verified contradiction. One physical model slot."""

import argparse
import asyncio
import json
from pathlib import Path
from unittest.mock import patch

from . import portfolio as base
from .choice import GUIDE, ChoiceMeter
from .run import LIMITS, MODELS, digest
from .tasks import SPECS, build, replay

HERE = Path(__file__).parent
OUT = HERE / "split"
ARMS = ("greedy", "single", "duplicate", "split", "handoff")
NEW = {
    f"n{i:02d}": (
        19073 + 97 * i,
        2 + i % 2,
        5 + (i // 2) % 4,
        1 + (i // 4) % 2,
        (0.065, 0.13, 0.19)[i % 3],
    )
    for i in range(24)
}


def instances():
    for k, spec in NEW.items():
        with patch.dict(SPECS, {k: spec}):
            t, witness = build(k)
            if not replay(t, witness):
                raise ValueError(k)
            yield k, t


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
                "choice.py",
                "split.py",
            )
        },
        "metric": "All 24 instances per model. End-to-end feasibility plus budget. Primary contrast split vs duplicate, secondary handoff vs single. First legal menu shared. One step per choice including invalid, forced propagation free. A solver without model calls gets eight decisions too.",
    }
    file = folder / "plan.json"
    serial = json.dumps(data, sort_keys=True, indent=2) + "\n"
    if file.exists() and file.read_text() != serial:
        raise ValueError("Frozen experiment changed")
    if not file.exists():
        file.write_text(serial)
    return digest(file)


async def solve(meter, task, arm, tape, shared):
    lanes = [base.Stream(), base.Stream()]
    g = 0
    for step in range(LIMITS["calls"]):
        lane, other = lanes[g], lanes[1 - g]
        incoming = (
            sorted(other.dead - lane.dead)
            if arm in ("duplicate", "split", "handoff")
            else []
        )
        if incoming:
            lane.dead.update(incoming)
            base.reduce_dead(task, lane.dead)
        answer, moves = lane.next(task)
        if answer is not None:
            return answer
        if not moves:
            raise ValueError("Unexpected exhaustion")
        p = lane.prefix
        owners = [
            lane.owner[q] for i in range(len(p), 0, -1) if (q := p[:i]) in lane.owner
        ]
        # Temporary exclusion of a live peer's in-flight branch. This is never
        # permanent negative evidence. Restore the option if no alternative exists.
        reserved = None
        if (
            arm == "split"
            and len(moves) > 1
            and other.prefix[: len(p)] == p
            and len(other.prefix) > len(p)
        ):
            first = other.prefix[len(p)]
            if first in moves and p + (first,) not in lane.dead:
                reserved = first
                moves = [o for o in moves if o != first]
        if arm == "greedy":
            choice = 0
        else:
            if not step:
                meter.calls.append(shared["call"])
            else:
                await meter.ask(base.packet(task, p, moves), [])
            choice = base.select(meter.calls[-1]["starts"], moves)
        actor = f"node{step}"
        row = {
            "lane": g,
            "prefix": p,
            "actor": actor,
            "ancestors": owners,
            "choice": choice,
            "reservation": reserved,
            "incoming": incoming,
            "size": len(moves),
            "dead": None,
            "terminal": False,
        }
        tape.append(row)
        if choice is not None:
            lane.prefix += (moves[choice],)
            lane.owner[lane.prefix] = actor
            final, left = lane.next(task)
            if final is not None:
                row["terminal"] = True
                return final
            if not left:
                row["dead"] = lane.prefix
                lane.dead.add(lane.prefix)
                base.reduce_dead(task, lane.dead)
        if arm in ("duplicate", "split") or (arm == "handoff" and row["dead"]):
            if arm == "handoff":
                # Fork exactly at the last surviving decision, retaining the
                # parent's commitments but letting the successor choose again.
                other.prefix = p
                other.owner = lane.owner.copy()
            g = 1 - g
    return None


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    with patch.multiple(
        base,
        Meter=ChoiceMeter,
        GUIDE=GUIDE,
        freeze=freeze,
        solve=solve,
        instances=instances,
        ARMS=ARMS,
    ):
        asyncio.run(base.run(args.out, args.live))
