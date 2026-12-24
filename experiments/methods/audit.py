"""Audit the immutable run data. This entry point has no live inference option."""

import asyncio
import sys
from collections import Counter
from unittest.mock import patch

from . import field, transfer
from .archive import field_version, mesh_version

core = field.core


def verify_manifest(current):
    inventory = core.source_hashes()
    saved = field.read(field.ROOT / "manifest.json")
    with patch.object(core, "source_hashes", return_value=field_version(inventory)):
        field.demand(
            core.fingerprint(field.manifest()) == core.fingerprint(saved),
            "first panel drift",
        )
    with (
        patch.object(core, "source_hashes", return_value=mesh_version(inventory)),
        patch.object(field, "CASES", transfer.transfer_tasks.CASES),
        patch.object(field, "settings", transfer.settings),
    ):
        field.demand(
            core.fingerprint(transfer.manifest()) == core.fingerprint(current),
            "second panel drift",
        )
    field.demand(inventory == core.source_hashes(), "source changes during audit")


def summary(folder):
    spec = field.read(folder / "manifest.json")
    scores = field.read(folder / "scores.json")
    rows = scores["rows"]
    keys = [(r["task"], r["model"], r["arm"]) for r in rows]
    field.demand(
        keys == list(map(tuple, spec["jobs"])) and len(set(keys)) == len(keys),
        "identity",
    )
    events = Counter()
    for row in rows:
        path = (
            folder
            / f"{row['task']}-{field.MODELS.index(row['model'])}-{row['arm']}.json"
        )
        raw = field.read(path)
        field.demand(
            path.with_suffix(".started").is_file()
            and row["hash"] == core.fingerprint(raw),
            "trial digest",
        )
        field.demand(
            (raw["case"], raw["usage"]["model"], raw["arm"])
            == (row["task"], row["model"], row["arm"]),
            "raw identity",
        )
        field.demand(row["within"] == field.pilot.analysis.within(raw), "admission")
        field.demand(
            row["ok"]
            == bool(
                raw["status"] == "done"
                and raw["public"]
                and row["grade"]
                and row["within"]
            ),
            "completion",
        )
        for key in ["tokens", "calls", "cost"]:
            field.demand(row[key] == raw["usage"][key], "usage")
        for e in raw["events"]:
            if e["kind"] in {
                "branch",
                "independent-driver",
                "method-confirmed",
                "discard-truncation",
                "crosscheck-replace",
            }:
                events[e["kind"], e.get("harness", "-")] += 1
    for arm, totals in scores["totals"].items():
        group = [r for r in rows if r["arm"] == arm]
        field.demand(
            all(round(sum(r[k] for r in group), 8) == v for k, v in totals.items()),
            "sum",
        )
    cases = field.CASES if folder == field.ROOT else transfer.transfer_tasks.CASES
    with patch.object(field.pilot.analysis, "CASES", cases):
        for other in field.ARMS[:2]:
            result = field.pilot.analysis.compare(
                [dict(r, case=r["task"]) for r in rows], other
            )
            field.demand(result == scores["comparisons"][other], "pairing")
    for key in ("domain", "model"):
        for name in sorted({r[key] for r in rows}):
            print(
                name,
                [
                    sum(r["ok"] for r in rows if r[key] == name and r["arm"] == arm)
                    for arm in field.ARMS
                ],
            )
    print(folder.name, len(rows), events)
    return scores


async def rescore():
    """Re-run only the graders on archived answers. Refuse all mutations."""
    current = field.read(transfer.ROOT / "manifest.json")
    verify_manifest(current)

    def compare(path, value):
        field.demand(
            core.fingerprint(field.read(path)) == core.fingerprint(value), path.name
        )

    with (
        patch.object(core, "freeze", compare),
        patch.object(sys, "argv", ["audit", "score"]),
    ):
        with patch.object(
            core, "source_hashes", return_value=field_version(core.source_hashes())
        ):
            await field.main()
        with patch.object(
            core, "source_hashes", return_value=mesh_version(core.source_hashes())
        ):
            await transfer.run()
    for folder in (field.ROOT, transfer.ROOT):
        summary(folder)


if __name__ == "__main__":
    asyncio.run(rescore())
