"""Audit series two and run a capped replication with function-level replacement."""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

from experiments.collective_runtime.audit import undo
from experiments.discovery import run as base
from src.harness.rebuild import Repairs
from src.security.integrity import source_hashes

from . import repeat
from . import run as paired
from .report import summarize


async def main(action):
    historical = action == "second"
    folder = repeat.FOLDER if historical else paired.ROOT / "third" / "trial"
    with (
        patch.object(paired, "HERE", folder),
        patch.object(paired.SwarmSearch, "record", paired.observe_event),
        patch.object(Repairs, "request", repeat.trace),
        patch.multiple(
            base,
            TASKS=paired.TASKS,
            reference=paired.reference,
            generate=paired.generate,
            config=paired.config,
            Lab=repeat.Trace,
            TrialModel=paired.Twin,
        ),
    ):
        spec = paired.manifest()
        spec["repeat"] = paired.fingerprint(Path(repeat.__file__).read_text())
        if historical:
            spec["version"] = paired.fingerprint(undo(source_hashes(), "rebuild/third"))
            spec["protocol"] += (
                " New draws on the same tasks after adding public failure recovery."
            )
        else:
            spec["final"] = paired.fingerprint(Path(__file__).read_text())
            spec["jobs"] = [j for j in paired.jobs() if j[1] == 0]
            spec["protocol"] = spec["protocol"].replace(
                "two repetitions", "one repetition"
            )
        spec = json.loads(json.dumps(spec))
        path = folder / "manifest.json"
        if historical or action == "report":
            print(json.dumps(summarize(folder, spec), indent=2))
            return
        if action == "freeze":
            folder.mkdir(exist_ok=False)
            base.save(path, spec)
            return
        if action != "live" or spec != json.loads(path.read_text()):
            raise ValueError("Check frozen configuration")
        gate = asyncio.Semaphore(4)

        async def submit(job):
            async with gate:
                await paired.pair(*job)

        await asyncio.gather(*(submit(job) for job in spec["jobs"]))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
