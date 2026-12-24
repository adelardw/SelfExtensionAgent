"""Historical inventory for scoring archived releases only."""

import json
from hashlib import sha256
from pathlib import Path


def before(hashes):
    original = Path(__file__).parent / "original"
    from experiments.adaptive_verification.archive import before as previous

    result = previous(hashes)
    for name, digest in json.loads((original / "changes.json").read_bytes()).items():
        body = (original / (Path(name).stem + ".snapshot")).read_bytes()
        if sha256(body).hexdigest() != digest:
            raise ValueError(f"Unexpected snapshot for {name}")
        result[name] = digest
    result.pop("src/harness/crosscheck.py", None)
    return result
