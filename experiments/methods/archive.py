"""Reconstruct prior *offline* experiment identities, never used by live jobs."""

import json
from hashlib import sha256
from pathlib import Path

NEW = ("src/harness/methods.py", "src/coding/task_router.py")


def mesh_version(hashes):
    """Previous runtime only, under offline manifest reconstruction."""
    from experiments.collective_runtime.audit import prior, version
    result = version(version(prior(hashes), "fresh_original"), "pilot_original")
    folder = Path(__file__).parents[1] / "collective_runtime" / "original"
    for path, digest in json.loads((folder / "changes.json").read_bytes()).items():
        body = (folder / (Path(path).stem + ".snapshot")).read_bytes()
        if sha256(body).hexdigest() != digest:
            raise ValueError(f"Damaged original {path}")
        result[path] = digest
    for name in (
        "src/coding/channels.py",
        "src/coding/resources.py",
        "src/harness/adaptation.py",
    ):
        result.pop(name, None)
    return result


def field_version(hashes):
    result = mesh_version(hashes)
    folder = Path(__file__).parent / "mesh_original"
    for path, digest in json.loads((folder / "changes.json").read_bytes()).items():
        body = (folder / (Path(path).stem + ".snapshot")).read_bytes()
        if sha256(body).hexdigest() != digest:
            raise ValueError(f"Damaged original {path}")
        result[path] = digest
    result.pop("src/coding/node_harness.py", None)
    return result


def before(hashes):
    hashes = field_version(hashes)
    result = hashes.copy()
    folder = Path(__file__).parent / "original"
    for path, digest in json.loads((folder / "changes.json").read_bytes()).items():
        body = (folder / (Path(path).stem + ".snapshot")).read_bytes()
        if sha256(body).hexdigest() != digest:
            raise ValueError(f"Damaged original {path}")
        result[path] = digest
    for path in NEW:
        result.pop(path, None)
    return result
