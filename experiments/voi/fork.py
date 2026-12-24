"""Mechanism test: replay two complementary first proposals at a known fork.
The held-out grader is used only after execution. Separate from end-to-end trials.
"""

import asyncio
import json
import sys
from unittest.mock import patch

from experiments.voi.run import HERE, base
from experiments.voi.tasks import _FAULTS, CASES


async def fork(name, m, arm, live):
    case = CASES[name]
    key = next(iter(case["modules"]))
    partial = [case["oracle"][key].replace(a, b) for a, b in _FAULTS[name][key]]
    sent = []
    calls = []
    parent = base.Replay._request

    async def simulate(self, messages, schema, effort, **kwargs):
        packet = json.loads(messages[-1]["content"])
        target = packet["target"][:-3]
        card = packet.get("possible_issues", {}).get("peer_evidence", {})
        mode = "control"
        if target == key:
            if len(calls) < 2:
                code = partial[len(calls)]
            else:
                mode = "continuation"
                code = case["oracle"][target]
            calls.append(mode)
            sent.append(
                {"source": card.get("actor"), "fields": sorted(card), "mode": mode}
            )
            if live and mode == "continuation":
                return await parent(self, messages, schema, effort, **kwargs)
        else:
            code = case["oracle"][target]
        with base.budget_for(self).reserve(100) as reservation:
            reservation.sent = True
        return schema(content=code)

    with patch.object(base.Replay, "_request", simulate):
        d = await base.attempt((name, m, arm), False)
    hidden = await base.grade(case, d["answer"])
    assert hidden["exit_code"] >= 0
    return {
        "job": d["job"],
        "sent": sent,
        "hidden": hidden["ok"],
        "status": d["status"],
        "usage": d["usage"],
        "error": d["error"],
        "receipt": base.fingerprint(d),
        "market": [
            e
            for e in d["events"]
            if e["kind"] in {"recursive-peer-market", "peer-result"}
            and (e.get("offers") or "gain" in e)
        ],
    }


async def main(live):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as temp:
        dest = HERE / "fork" if live else Path(temp)
        dest.mkdir(exist_ok=True)
        arms = ("vertical", "broadcast", "addressed")
        with (
            patch.object(base, "ROOT", dest),
            patch.object(base, "config", fork_config),
        ):
            spec = {
                "script": base.fingerprint(Path(__file__).read_text()),
                "runtime": base.manifest()["version"],
                "tasks": base.fingerprint(CASES),
            }
            base.store(dest / "protocol.json", spec)
            rows = []
            for i, name in enumerate(CASES):
                for m in range(2 if live else 1):
                    for j in range(len(arms)):
                        row = await fork(name, m, arms[(j + i + m) % len(arms)], live)
                        print(
                            row["job"],
                            row["sent"][2:],
                            row["market"],
                            row["hidden"],
                            row["error"],
                        )
                        rows.append(row)
            base.store(dest / "scores.json", rows)


def fork_config(c, model, arm):
    from experiments.voi.run import config

    cfg = config(c, model, arm)
    if arm == "vertical":
        cfg["swarm_edge_mask"] = 2
    return cfg


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["--live"]):
        raise SystemExit("use no flags to simulate or --live")
    asyncio.run(main(bool(sys.argv[1:])))
