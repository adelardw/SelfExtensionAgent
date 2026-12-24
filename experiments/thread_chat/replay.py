"""Offline paired trial on frozen drafts. No provider, no updates to previous reports."""

import asyncio
import json
from unittest.mock import patch

from experiments.swarm_exchange import channel_control as control
from experiments.swarm_exchange import replay

ARMS = (*replay.ARMS, "auto")


async def run():
    original = replay.settings

    def settings(arm, model):
        return dict(original("legacy", model), swarm_exchange=arm)

    with replay.study(), patch.object(replay, "settings", settings):
        rows = [
            await replay.attempt(task, model, arm, order)
            for task in replay.source.CASES
            for model in replay.MODELS
            for order in range(2)
            for arm in ARMS
        ]
    with patch.object(replay, "ARMS", ARMS):
        report = replay.summarize(rows)
    for i in range(0, len(rows), len(ARMS)):
        group = rows[i : i + len(ARMS)]
        assert all(r["within"] and not r["timeout"] for r in group)
    for arm in ARMS[:-1]:
        pairs = [
            (r, rows[i - i % len(ARMS) + len(ARMS) - 1])
            for i, r in enumerate(rows)
            if r["arm"] == arm
        ]
        report["paired"]["auto-" + arm] = {
            "wins": sum(a["ok"] and not b["ok"] for b, a in pairs),
            "losses": sum(b["ok"] and not a["ok"] for b, a in pairs),
            "same_files": sum(a["final"] == b["final"] for b, a in pairs),
        }
    report["control"] = await control.run()
    results = [await control.trial(h, "auto") for h in control.SPACE]
    report["control"]["auto"] = {
        "n": len(results),
        "correct": sum(ok for ok, _ in results),
        "distinct_inputs": sorted({n for _, n in results}),
    }
    return dict(report, rows=rows)


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run()), indent=2, sort_keys=True))
