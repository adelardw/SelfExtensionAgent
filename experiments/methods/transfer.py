"""Second independent panel. Compare the updated runtime on new tasks only."""

import asyncio
from unittest.mock import patch

from . import controls, field, transfer_controls, transfer_tasks

ROOT = field.BASE / "transfer"
CATALOG = field.read(field.BASE / "catalogue.json")
base_settings = field.settings
base_manifest = field.manifest


def settings(arm, model):
    result = base_settings(arm, model)
    if arm == "recursive":
        result["orchestration"] = {**result["orchestration"], **CATALOG}
    return result


def manifest():
    data = base_manifest()
    for path in [
        "field.py",
        "transfer.py",
        "catalogue.json",
        "transfer_tasks.py",
        "transfer_controls.py",
    ]:
        data["files"]["methods/" + path] = field.core.fingerprint(
            (field.BASE / path).read_text()
        )
    return data


async def run():
    with (
        patch.object(field, "ROOT", ROOT),
        patch.object(field, "CASES", transfer_tasks.CASES),
        patch.object(field, "settings", settings),
        patch.object(controls, "CONTROL", transfer_controls.CONTROL),
        patch.object(field, "manifest", manifest),
    ):
        await field.main()


if __name__ == "__main__":
    asyncio.run(run())
