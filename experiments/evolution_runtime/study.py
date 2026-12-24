"""Offline interventions with identical proposal tapes. No model or hidden rewards in search."""

import asyncio
import json
from collections import Counter
from unittest.mock import patch

from experiments.swarm_exchange import replay
from src.coding.swarm_search import SwarmSearch


async def run():
    base = replay.settings
    record = SwarmSearch.record
    events = Counter()

    def observe(search, kind, **data):
        if kind in {
            "evolution-choice",
            "portfolio-credit",
            "recursive-partial-return",
            "evolution-rollback",
        }:
            events[kind] += 1
        if kind == "evolution-choice" and data["applied"]:
            events["promotion"] += 1
        record(search, kind, **data)

    def settings(arm, model):
        return dict(
            base("legacy", model),
            swarm_exchange="auto",
            swarm_evolution=arm != "control",
            swarm_pair_probe=arm == "explore",
        )

    rows = []
    with (
        replay.study(),
        patch.object(replay, "settings", settings),
        patch.object(SwarmSearch, "record", observe),
    ):
        for task in replay.source.CASES:
            for model in replay.MODELS:
                for order in range(2):
                    for arm in ("control", "portfolio", "explore"):
                        events.clear()
                        row = await replay.attempt(task, model, arm, order)
                        assert row["within"] and not row["timeout"]
                        rows.append(dict(row, events=dict(events)))
                    assert rows[-1]["inputs"] == rows[-2]["inputs"] == rows[-3]["inputs"]
    summary = {}
    for arm in ("control", "portfolio", "explore"):
        group = [r for r in rows if r["arm"] == arm]
        counts = Counter()
        for row in group:
            counts.update(row["events"])
        summary[arm] = {
            k: sum(r[k] for r in group)
            for k in ("ok", "public", "calls", "workers", "pair", "nested")
        }
        summary[arm]["events"] = dict(counts)
    return {"rows": rows, "summary": summary}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run()), indent=2, sort_keys=True))
