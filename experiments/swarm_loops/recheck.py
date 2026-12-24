"""Run the frozen primary controller on previously saved proposals without inference."""

import asyncio
import json

from .analyze import ROOT, read
from .replay import confirm
from .run import campaign, spec


def recheck():
    confirm()
    locked = read(ROOT / "manifest.json")
    current = json.loads(json.dumps(spec()))
    # confirm() compared the historical core excluding only the later observer.
    current["core"] = locked["core"]
    if current != locked:
        raise ValueError("Protocol changed")
    asyncio.run(campaign(False))


if __name__ == "__main__":
    recheck()
