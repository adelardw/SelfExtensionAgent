"""Restore the verified pre-routing inventory only for regrading frozen trials."""

import json
from hashlib import sha256
from pathlib import Path


def before(hashes):
    original = Path(__file__).parent / "original"
    from experiments.verification.archive import before as before_verification
    result = before_verification(hashes)
    for name, digest in json.loads((original / "changes.json").read_bytes()).items():
        if (
            sha256(
                (original / (Path(name).stem + ".snapshot")).read_bytes()
            ).hexdigest()
            != digest
        ):
            raise ValueError(f"Unexpected snapshot for {name}")
        result[name] = digest
    for module in ("repair_policy", "repair_tools"):
        result.pop(f"src/harness/{module}.py")
    return result
