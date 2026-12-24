"""Recompute the paired comparisons without inference, optionally re-run the graders."""

import argparse
import asyncio
import json
from collections import Counter

from experiments.collective_runtime.audit import (
    compact_version,
    repair_default_version,
    repair_holdout_version,
)
from experiments.diverse_swarm import report as archived
from experiments.diverse_swarm.regrade import replay
from experiments.repair_default import run as defaults
from experiments.repair_holdout import run as holdout

from . import run as pilot


def block(inventory):
    d = archived.d
    data = archived.audit(
        inventory,
        feature="swarm_compact_edit",
        events_only={"edit-format", "local-proof"},
    )
    for arm, values in data["arms"].items():
        rows = [archived.load(p) for p in sorted(d.DATA.glob(f"*-{arm}.json"))]
        events = [e for r in rows for e in r["events"]]
        values["representations"] = Counter(
            e["representation"] for e in events if e["kind"] == "edit-format"
        )
        values["local_proof"] = Counter(
            e["outcome"] for e in events if e["kind"] == "local-proof"
        )
        values["public_without_artifact"] = [
            [v["case"], v["model"]]
            for v in archived.load(d.DATA / "scores.json")["rows"]
            if v["arm"] == arm and v["public"] and not v["artifact"]
        ]
        values["by_case"] = {
            name: {
                "tokens": sum(r["usage"]["tokens"] for r in rows if r["case"] == name),
                "calls": sum(r["usage"]["calls"] for r in rows if r["case"] == name),
                "solved": sum(c == name for c, m in values["solved"]),
            }
            for name in d.CASES
        }
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--regrade", action="store_true")
    args = parser.parse_args()
    output = {}
    for name, protocol, inventory in [
        ("pilot", pilot, compact_version),
        ("holdout", holdout, repair_holdout_version),
        ("defaults", defaults, repair_default_version),
    ]:
        with protocol.inputs(), archived.d.study():
            output[name] = block(inventory)
            if args.regrade:
                asyncio.run(replay())
    if not args.regrade:
        print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
