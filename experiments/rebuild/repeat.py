"""Fresh draws after allowing a nonzero public exit to request reconstruction."""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

from experiments.discovery import run as base
from src.harness.rebuild import Repairs, failure_class

from . import run as paired
from .report import summarize

FOLDER = paired.ROOT / "second" / "trial"
REQUEST = Repairs.request


def trace(self, *args, **kwargs):
    proposal = REQUEST(self, *args, **kwargs)
    paired.CURRENT.get()["actions"].append(
        ("request", "ready" if proposal else "skipped")
    )
    return proposal


class Trace(paired.Observer):
    async def execute(self, name, args, readonly=False):
        result = await super().execute(name, args, readonly)
        if name == "check" and not result.get("ok"):
            self.log.append(("failure", failure_class(result)))
        return result


async def main(action):
    with (
        patch.object(paired, "HERE", FOLDER),
        patch.object(paired.SwarmSearch, "record", paired.observe_event),
        patch.object(Repairs, "request", trace),
        patch.multiple(
            base,
            TASKS=paired.TASKS,
            reference=paired.reference,
            generate=paired.generate,
            config=paired.config,
            Lab=Trace,
            TrialModel=paired.Twin,
        ),
    ):
        spec = paired.manifest()
        spec["repeat"] = paired.fingerprint(Path(__file__).read_text())
        spec["protocol"] += (
            " New draws on the same tasks after adding public failure recovery."
        )
        spec = json.loads(json.dumps(spec))
        path = FOLDER / "manifest.json"
        if action == "report":
            print(json.dumps(summarize(FOLDER, spec), indent=2))
            return
        if action == "freeze":
            FOLDER.mkdir(exist_ok=False)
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
