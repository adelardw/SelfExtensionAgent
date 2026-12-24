"""Mechanism test only. Inject one partial draft, real worker for its sibling."""

import asyncio
import json
import sys
from pathlib import Path

from .run import CASES, HERE, base, manifest

PARTIAL = "def bend(x,y):\n    return (x-y)**2\n"  # passes only the zero case
base.CASES = {"raster": CASES["raster"]}
base.ROOT = HERE / "channel"
base.ARMS = ("serial", "chain")


class WithFailure(base.Replay):
    injected = False

    async def _request(self, messages, schema, *args, **kwargs):
        if not self.injected:
            target = json.loads(messages[-1]["content"])["target"]
            if target != "bend.py":
                raise ValueError("Unexpected order")
            self.injected = True
            # This synthetic worker still spends a slot in the common scheduler.
            self.admissions.append("injected")
            return (
                schema(lines=PARTIAL.splitlines())
                if "lines" in schema.model_fields
                else schema(content=PARTIAL)
            )
        return await super()._request(messages, schema, *args, **kwargs)


def spec():
    m = manifest()
    m["driver"] = base.fingerprint(Path(__file__).read_text())
    m["protocol"] = (
        "Post-hoc mechanism check on raster. Scripted owner and first worker. "
        "Count injected slot, all later workers via API. Serial vs chain. "
        "Measure delivery before the second call. Keep separate from trial."
    )
    return m


base.Replay = WithFailure
base.manifest = spec
if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    asyncio.run(base.main(sys.argv[1:]))
