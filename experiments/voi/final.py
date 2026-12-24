"""Final development run. Fix revision, rerun complete design and fork."""
import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from . import fork
from .run import HERE, base, manifest


def final_spec():
    return {
        **manifest(),
        "final": base.fingerprint(Path(__file__).read_text()),
        "phase": "post hoc integration checks and cold single draft routing",
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    base.ROOT = HERE / "final"
    base.manifest = final_spec
    if sys.argv[1:] == ["fork", "--live"]:
        with patch.object(fork, "HERE", base.ROOT):
            asyncio.run(fork.main(True))
    else:
        asyncio.run(base.main(sys.argv[1:]))
