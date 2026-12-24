"""Audit the frozen line format and run the same jobs with adaptive delivery."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from experiments.collective_runtime.audit import undo
from src.security.integrity import source_hashes

from . import archive, final
from . import run as paired

manifest = paired.manifest
save = archive.run.save


def audited():
    cfg = manifest()
    if sys.argv[1] == "third":
        cfg["version"] = paired.fingerprint(undo(source_hashes(), "rebuild/wire"))
    else:
        cfg["wire"] = paired.fingerprint(Path(__file__).read_text())
    return cfg


def logged(path, row):
    save(path.parent / "wire" / path.name, row)


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "archive":
        with patch.object(archive.run, "save", logged):
            asyncio.run(archive.main())
    else:
        with (
            patch.object(paired, "manifest", audited),
            patch.object(
                paired,
                "ROOT",
                paired.ROOT if action == "third" else paired.ROOT / "wire",
            ),
        ):
            asyncio.run(final.main("report" if action == "third" else action))
