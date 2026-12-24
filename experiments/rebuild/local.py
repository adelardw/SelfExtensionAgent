"""Audit wire snapshots and replay the unchanged archived regression on current runtime."""

import asyncio
import sys
from unittest.mock import patch

from experiments.collective_runtime.audit import undo
from src.security.integrity import source_hashes

from . import archive, final, wire
from . import run as paired


def audited():
    cfg = wire.audited()
    cfg["version"] = paired.fingerprint(undo(source_hashes(), "rebuild/local"))
    return cfg


def logged(path, row):
    wire.save(path.parent / "local" / "checked.json", row)


if __name__ == "__main__":
    if sys.argv[1] == "archive":
        with patch.object(archive.run, "save", logged):
            asyncio.run(archive.main())
    elif sys.argv[1] == "report":
        with (
            patch.object(paired, "manifest", audited),
            patch.object(paired, "ROOT", paired.ROOT / "wire"),
        ):
            asyncio.run(final.main("report"))
    else:
        raise ValueError("archive or report")
