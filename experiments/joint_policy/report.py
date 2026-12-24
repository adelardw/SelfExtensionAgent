"""Audit matched settings, immutable receipts and exploratory diagnostic coverage."""

import asyncio
import json
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from experiments.collective_runtime.audit import (
    joint_delivery_version,
    joint_pilot_version,
)
from experiments.independent_references import report as archived
from experiments.recovery_cost import report as recovery
from src.harness.joint import extremes
from src.harness.project_probes import compile_project
from src.harness.references import compare, observe

from . import repeat
from . import run as pilot
from .run import ROOT, run


def audit(series=pilot):
    historical = (
        patch.object(
            run.core,
            "source_hashes",
            return_value=joint_pilot_version(run.core.source_hashes()),
        )
        if series is pilot
        else patch.object(
            run.core, "source_hashes", return_value=joint_delivery_version(run.core.source_hashes())
        )
    )
    with series.study(), historical:
        frozen = series.manifest()
        for arms in frozen["settings"].values():
            before, after = arms["previous"], arms["recursive"]
            if before["swarm_joint"] is not False or after != {
                **before,
                "swarm_joint": True,
            }:
                raise ValueError("unmatched treatment")
        rows = archived._audit(series.ROOT, frozen)
        if any(
            e["kind"].startswith("joint-")
            for r in rows
            if r["arm"] == "previous"
            for e in r["events"]
        ):
            raise ValueError("baseline contamination")
        return rows


def summary(series=pilot):
    rows = audit(series)
    treated = [r for r in rows if r["arm"] == "recursive"]
    events = [e for r in treated for e in r["events"]]
    results = [e for e in events if e["kind"] == "joint-result"]
    designers = [
        e for e in events if e["kind"] == "joint-design" and e["actor"] != "local"
    ]
    with series.study():
        return {
            "arms": archived.describe(rows),
            "pairs": run.compare(rows, "previous"),
            "joint": {
                "admissions": Counter(
                    e["selected"] for e in events if e["kind"] == "joint-choice"
                ),
                "receipts": Counter(e["method"] for e in results),
                "evidence": Counter(e["evidence"] for e in results),
                "admitted_designer_inputs": sum(e["accepted"] for e in designers),
                "designer_responses": len(designers),
                "disputed": sum(e["disputed"] for e in results),
                "supported": sum(e["supported"] for e in results),
                "tokens": sum(e["tokens"] for e in results),
                "calls": sum(e["calls"] for e in results),
                "usd": round(sum(e["usd"] for e in results), 9),
            },
            "differences": recovery.diagnostics(rows)["discordant"],
        }


async def replay():
    """Only public contracts select replay cases. Attach hidden labels after probing."""
    rows = []
    for series in (recovery.fresh, recovery.transfer):
        for r in recovery.audit(series):
            c = series.CASES[r["case"]]
            project = compile_project(c.goal(), c.targets, ["public"])
            if not r["public"] or not project or not project.references:
                continue
            original = project.references.panel
            more = extremes(c.goal(), original)
            if not more:
                continue
            panel = original + more
            requests = [(n, t.args) for t in panel for n in t.names]
            obs = await observe(r["answer"], requests, None)
            if obs is None:
                raise ValueError("unavailable observation")
            before, _, unknown = compare(original, obs)
            after, _, missing = compare(panel, obs)
            rows.append(
                {
                    "hash": r["hash"],
                    "case": r["case"],
                    "before": len(before),
                    "after": len(after),
                    "unknown": unknown + missing,
                    "hidden": r["hidden"],
                }
            )
    return {
        "sources": run.core.fingerprint(run.core.source_hashes()),
        "script": run.core.fingerprint(Path(__file__).read_text()),
        "rows": rows,
    }


if __name__ == "__main__":
    if sys.argv[1:] == ["replay"]:
        data = asyncio.run(replay())
        old = run.run.read(ROOT / "replay.json")
        if (
            old["rows"] != data["rows"]
            or old["sources"]
            != run.core.fingerprint(joint_pilot_version(run.core.source_hashes()))
            or old["script"]
            != run.core.fingerprint((ROOT.parent / "first/report.snapshot").read_text())
        ):
            raise ValueError("archive replay differs")
        print(
            Counter(
                (
                    r["case"],
                    r["hidden"],
                    bool(r["before"]),
                    bool(r["after"]),
                    bool(r["unknown"]),
                )
                for r in data["rows"]
            )
        )
    elif sys.argv[1:] == ["repeat"]:
        print(json.dumps(summary(repeat), indent=2))
    elif not sys.argv[1:]:
        print(json.dumps(summary(), indent=2))
    else:
        raise ValueError("expected replay, repeat or no arguments")
