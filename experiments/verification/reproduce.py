"""Recompute historical cohorts with today's verifier, without altering frozen files."""

import argparse
import asyncio
from unittest.mock import patch

from experiments.crosscheck.archive import before

from . import audit, offline, reference


async def check(group, save=False):
    core = audit.core
    runs = {
        "reference": (reference.main, "reference.json"),
        "offline": (offline.main, "offline.json"),
        "recheck": (audit.replay, "recheck.json"),
    }
    runner, filename = runs[group]
    saved = audit.read(audit.ROOT / filename)
    audit.demand(core.inspect()["status"] == "verified", "integrity")
    current = core.fingerprint(core.source_hashes())
    # Historical and current inventories differ. Report the two independently.
    print("Record", saved["sources"], "current", current)
    with patch.object(core, "freeze") as store:
        await runner()
    store.assert_called_once()
    path, result = store.call_args.args
    audit.demand(
        path == audit.ROOT / filename and result["sources"] == current, "output"
    )
    if group == "reference":
        audit.demand(
            core.fingerprint(before(core.source_hashes())) == saved["sources"],
            "original inventory",
        )
        for key in ("rows", "runner", "fixtures"):
            audit.demand(result[key] == saved[key], key)
        print(group, "reproduced")
        return
    if group == "recheck":
        historical = (
            audit.ROOT.parent / "crosscheck" / "original" / "audit.snapshot"
        ).read_text()
        audit.demand(
            core.fingerprint(historical) == saved["scorer"], "historical scorer"
        )
        audit.demand(
            core.fingerprint((audit.ROOT / "audit.py").read_text()) == result["scorer"],
            "current scorer",
        )
        for key in ("rows", "totals", "offline"):
            audit.demand(result[key] == saved[key], key)
        print(group, "reproduced")
        return

    audit.demand(result["runner"] == saved["runner"], "runner")
    # Keep both versions. The current policy has a stricter control and
    # records an extra 'recovered' field. Never rewrite historical results.
    for cohort in ("primary", "replay"):
        for old, new in zip(saved[cohort]["rows"], result[cohort]["rows"], strict=True):
            for key in old:
                if key != "sensitivity":
                    audit.demand(old[key] == new[key], (cohort, old["hash"], key))
            for metric, baseline in old["sensitivity"].items():
                actual = new["sensitivity"].get(metric)
                if actual != baseline:
                    print(
                        "Sensitivity changed",
                        cohort,
                        old["case"],
                        old["model"],
                        old["arm"],
                        metric,
                        baseline,
                        actual,
                    )
    print("Fixed-answer decisions reproduced")
    if save:
        core.freeze(audit.ROOT / "current.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=["offline", "recheck", "reference"])
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    asyncio.run(check(args.group, args.save))
