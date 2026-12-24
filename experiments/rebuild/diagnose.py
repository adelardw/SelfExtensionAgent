"""Inspect eligibility on an independent draw. No source or model output retained."""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

from experiments.discovery import run as base
from src.harness.rebuild import Repairs, interface, sha

from . import repeat
from . import run as paired


def trace(self, search, fc, rh, task, remaining):
    ws = search.o.ws
    result = repeat.REQUEST(self, search, fc, rh, task, remaining)
    for name in fc:
        domain = search.experiments.domains.get(name)
        if not domain:
            continue
        path = domain.path
        t = self.created.get(path, "")
        paired.CURRENT.get()["actions"].append(
            [
                "request",
                {
                    "remaining": remaining,
                    "rep_left": search.rep_left,
                    "task": len(task.encode()),
                    "version": search.o.control.version(),
                    "exact": self.failed.get(name) == (ws.revision, sha(t)),
                    "owned": bool(t),
                    "read": rh.get(path) == sha(t),
                    "current": ws.file_digest(path) == sha(t),
                    "signature": bool(interface(t, domain.function)),
                    "attempts": self.attempts.get(name, 0),
                    "ready": bool(result),
                },
            ]
        )
    return result


async def main(case, m):
    folder = Path(__file__).parent / "diagnostic" / (case + "-" + str(m))
    folder.mkdir(parents=True, exist_ok=False)
    with (
        patch.object(paired, "HERE", folder),
        patch.object(paired.SwarmSearch, "record", paired.observe_event),
        patch.object(Repairs, "request", trace),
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
        base.save(
            folder / "manifest.json",
            {
                "version": paired.manifest()["version"],
                "script": paired.fingerprint(Path(__file__).read_text()),
                "config": paired.config(base.MODELS[m], "rebuild"),
            },
        )
        await paired.pair(case, 0, m, ["rebuild"])
        row = json.loads(next(folder.glob("*-rebuild.json")).read_text())
        print([a for a in row["actions"] if a[0] == "request"][:2])


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2])))
