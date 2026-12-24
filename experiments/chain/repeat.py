"""A declared post-hoc repeat with identical final runtime, prompts and caps."""

import asyncio
import sys
from pathlib import Path

from .final import CASES, HERE, base, spec


def repeat_spec():
    row = spec()
    row["repeat"] = base.fingerprint(Path(__file__).read_text())
    row["protocol"] += (
        " Post-hoc repeat on the same final workload. No new independent tasks."
    )
    return row


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    base.CASES = CASES
    base.ROOT = HERE / "repeat"
    base.manifest = repeat_spec
    asyncio.run(base.main(sys.argv[1:]))
