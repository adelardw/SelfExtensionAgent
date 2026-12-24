"""Same fixtures and arms after enabling compact public examples. Development repeat."""
import asyncio
import sys
from pathlib import Path

from .run import HERE, base, manifest


def confirmation():
    return {
        **manifest(),
        "repeat": base.fingerprint(Path(__file__).read_text()),
        "phase": "post hoc development repeat on same fixtures, all jobs",
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    base.ROOT = HERE / "repeat"
    base.manifest = confirmation
    asyncio.run(base.main(sys.argv[1:]))
