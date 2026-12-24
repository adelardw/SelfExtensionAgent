"""Reproduce the cold-start decision and the budget boundary without inference."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

from experiments.architecture_review.audit import Planner
from experiments.seven.audit import audit
from src.coding.harness import CodingHarness
from src.harness.coevolution import SPACE, Joint, distance
from src.runtime import hitl


def inheritance():
    # Invoke production selection for every single hint on a fresh repair wave.
    graph = NS(stage="part", hints=[])
    owner = NS(
        policy=NS(budget=NS(packet=lambda: {"remaining": 30000}, auxiliary_left=3)),
        parent_reserve=2000,
        scheduler=NS(remaining=3),
        control=NS(deadline_at=None, version=lambda: 0),
    )
    log = []
    s = NS(
        o=owner,
        hierarchy=graph,
        stage_preview=True,
        record=lambda name, **event: log.append(event),
    )
    j = Joint(s)
    seed = j.select("main", "repair")
    changed = 0
    for g in SPACE:
        graph.hints = [{"genes": "".join(map(str, g))}]
        selected = j.select("main", "repair")
        assert log[-1]["inherited"] == 1
        changed += int(selected != seed)
    # Exhaust all ordered seed/hint pairs for the single-hint score inequality.
    # Enumerating x is equivalent to taking the largest violation over candidates.
    d = [[distance(x, y) for y in SPACE] for x in SPACE]
    k = [[max(0, 3 - v) for v in row] for row in d]
    violations = sum(
        any(k[x][p] - d[a][x] > k[a][p] for x in range(len(SPACE)))
        for a in range(len(SPACE))
        for p in range(len(SPACE))
    )
    return {
        "seed": list(seed),
        "single_hint_trials": len(SPACE),
        "changed": changed,
        "seed_hint_pairs": len(SPACE) ** 2,
        "strict_violations": violations,
    }


async def resume():
    # Keep one wall-clock deadline, start two separate top-level invocations.
    rows = []
    with TemporaryDirectory() as tmp, patch.object(hitl, "_work_mode", {"": "auto"}):
        for again in [False, True]:
            host = CodingHarness(
                Path(tmp).resolve(),
                model=Planner(),
                config={
                    "max_turns": 1,
                    "max_wall_seconds": 600,
                    "max_total_tokens": 2000,
                    "model": "fixture",
                    "orchestration": {"enabled": True},
                },
            )
            result = await host.run("Fix x.py", resume=again)
            assert result["completion"]["state"] == "turn_limit"
            deadline = result["completion"]["deadline_at"]
            if not again:
                first = deadline
            budget = result["token_budget"]
            rows.append(
                {
                    "resume": again,
                    "same_deadline": deadline == first,
                    **{k: budget[k] for k in ("accounted", "limit", "remaining")},
                }
            )
    return rows


async def run():
    return {
        "inheritance": inheritance(),
        "resume": await resume(),
        "sessions": await audit(),
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run()), indent=2))
