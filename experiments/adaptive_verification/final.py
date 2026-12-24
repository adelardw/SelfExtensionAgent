"""Fresh recursive runs after the final-schema and dispute fixes. Baselines are archived."""

import argparse
import asyncio
from pathlib import Path
from unittest.mock import patch

from . import field
from .archive_field import before

ARCHIVED = field.ROOT
ROOT = ARCHIVED.parent / "final"
core, pilot = field.core, field.pilot


def manifest():
    base = field.read(field.ROOT / "manifest.json")
    current = field.manifest()
    recorded = {**current, "sources": core.fingerprint(before(core.source_hashes()))}
    field.demand(
        core.fingerprint(base) == core.fingerprint(recorded),
        "changed tasks or settings",
    )
    return {
        "field": core.fingerprint(base),
        "sources": current["sources"],
        "runner": core.fingerprint(Path(__file__).read_text()),
        "jobs": [job for job in field.jobs() if job[2] == "recursive"],
        "design": "All recursive runs repeated after the policy change. Reuse unchanged solo and flat controls. Same tasks, exploratory only.",
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "score", *map(str, range(6))])
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        ROOT.mkdir(exist_ok=True)
    else:
        field.demand((ROOT / "manifest.json").is_file(), "prepare first")
    spec = manifest()
    core.freeze(ROOT / "manifest.json", spec)
    if args.action == "prepare":
        return
    original = pilot.path_for

    def path(name, model, arm):
        previous = original(name, model, arm)
        return (ROOT if arm == "recursive" else ARCHIVED) / previous.name

    with (
        patch.object(pilot, "CASES", field.CASES),
        patch.object(pilot, "Lab", field.retry.run.past.ProjectLab),
        patch.object(pilot, "settings", field.settings),
        patch.object(pilot.analysis, "settings", field.settings),
        patch.object(pilot, "path_for", path),
    ):
        if args.action == "score":
            with patch.object(field, "ROOT", ROOT):
                await field.score()
            return
        if not args.live:
            parser.error("--live required")
        for job in spec["jobs"][int(args.action) :: 6]:
            await pilot.trial(*job)


if __name__ == "__main__":
    asyncio.run(main())
