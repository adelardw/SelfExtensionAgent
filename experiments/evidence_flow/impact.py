"""Recompute addressed check outcomes, independently of controller decisions."""

import json
from collections import Counter

from experiments.swarm_validation.tasks import check, replay

from . import panel
from .run import HERE, read


def measure():
    tasks = read(panel.PANEL / "plan.json")["tasks"]
    results = {}
    for model in ("q9", "m3"):
        stats = Counter()
        transfers = []
        for key in panel.SPECS:
            row = read(panel.PANEL / f"{model}-{key}-flow.json")
            task = tasks[key]
            history = {}
            for c in row["calls"]:
                starts = c["starts"]
                bad = set(check(task, starts))
                stats["calls"] += 1
                stats["missing"] += starts is None
                stats["malformed"] += starts is not None and 0 in bad
                packet = c.get("packet", {})
                card = packet.get("possible_issues", {}).get("peer_evidence")
                if card:
                    before = set(check(task, json.loads(packet["draft"])))
                    peer = history[card["actor"]]
                    if (
                        not card.get("peer_passes")
                        or card["peer_passes"] != sorted(before - peer)[:8]
                        or card["preserve"] != sorted(peer - before)[:8]
                    ):
                        raise ValueError("unearned transfer")
                    stats["delivered"] += 1
                    stats["closed_target"] += bool(set(card["peer_passes"]) - bad)
                    stats["new_failures"] += bool(bad - before)
                    stats["improved"] += len(bad) < len(before)
                    stats["worse"] += len(bad) > len(before)
                    stats["solved"] += replay(task, starts)
                    transfers.append(
                        {
                            "task": key,
                            "source": card["actor"],
                            "recipient": c["actor"],
                            "target": card["peer_passes"],
                            "failed_before": sorted(before),
                            "failed_after": sorted(bad),
                        }
                    )
                history[c["actor"]] = bad
        results[model] = {"counts": dict(stats), "transfers": transfers}
    return results


if __name__ == "__main__":
    data = measure()
    path = HERE / "impact.json"
    if path.exists() and read(path) != data:
        raise RuntimeError("Result drift")
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    for model, value in data.items():
        print(model, value["counts"])
