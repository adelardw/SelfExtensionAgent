"""Post-hoc repeat. Same tasks and caps, distinct storage."""

import asyncio
import sys
from pathlib import Path

from .run import HERE, base, manifest


def spec():
    return {
        **manifest(),
        "repeat": base.fingerprint(Path(__file__).read_text()),
        "phase": "Post-hoc development repeat after observing the initial scores",
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    base.ROOT = HERE / "repeat"
    base.manifest = spec
    asyncio.run(base.main(sys.argv[1:]))
