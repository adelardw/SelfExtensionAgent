"""Reconstruct the archived source fingerprint for offline comparisons only."""

import json
from hashlib import sha256
from pathlib import Path


def before(hashes):
    original = Path(__file__).parent / "original"
    from experiments.methods.archive import before as restore

    result = restore(hashes)
    for name in ("src/coding/swarm_graph.py", "src/coding/swarm_search.py"):
        body = (
            original.parent / "field" / "original" / (Path(name).stem + ".snapshot")
        ).read_bytes()
        result[name] = sha256(body).hexdigest()
    for name, digest in json.loads((original / "changes.json").read_bytes()).items():
        body = (original / (Path(name).stem + ".snapshot")).read_bytes()
        if sha256(body).hexdigest() != digest:
            raise ValueError(f"Unexpected snapshot for {name}")
        result[name] = digest
    result.pop("src/harness/action_policy.py", None)
    return result
