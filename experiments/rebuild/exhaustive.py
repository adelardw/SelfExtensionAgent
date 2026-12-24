"""Evaluate the archived and repaired functions separately on a larger finite domain."""

import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from src.coding.harness import Workspace
from src.harness.recovery import fingerprint

from .archive import FILES, ROOT

# Input runs come from pairs of bit transitions. The oracle groups consecutive
# occupied positions by distance. No call to the original harness oracle.
SUITE = """
from itertools import product
from glue import glue
import json

rows = []
for n in range(13):
    attempts = errors = mutations = 0
    for bits in product((False, True), repeat=n):
        padded = (False, *bits, False)
        edges = [i for i in range(n+1) if padded[i] != padded[i+1]]
        spans = list(zip(edges[::2], edges[1::2]))
        positions = [i for i,b in enumerate(bits) if b]
        for gap in range(n+2):
            expected = []
            if positions:
                start = prev = positions[0]
                for pos in positions[1:]:
                    if pos > prev + gap + 1:
                        expected.append((start, prev+1))
                        start = pos
                    prev = pos
                expected.append((start, prev+1))
            data = spans.copy()
            got = glue(data, gap)
            attempts += 1
            errors += int(got != expected)
            mutations += int(data != spans)
    rows.append([n, attempts, errors, mutations])
print(json.dumps(rows))
"""


async def evaluate(source):
    with TemporaryDirectory() as td:
        root = Path(td).resolve()
        (root / "glue.py").write_text(source)
        (root / "suite.py").write_text("import sys\nsys.path.insert(0,'.')\n" + SUITE)
        ws = Workspace(root, root / ".sea/check", {})
        try:
            result = await ws.command(
                [sys.executable, "-I", "-B", "suite.py"], timeout=10, clean_room=True
            )
        finally:
            ws._scratch.cleanup()
    if not result.get("ok") or any(
        result.get(k) for k in ("timed_out", "denied", "truncated")
    ):
        raise RuntimeError("Could not run finite suite")
    rows = json.loads(result["output"])
    assert len(rows) == 13
    for n, (index, cases, errors, mutations) in enumerate(rows):
        assert (
            index == n
            and cases == 2**n * (n + 2)
            and 0 <= errors <= cases
            and 0 <= mutations <= cases
        )
    return {
        "cases": sum(r[1] for r in rows),
        "errors": sum(r[2] for r in rows),
        "mutations": sum(r[3] for r in rows),
        "by_length": rows,
    }


async def main():
    saved = json.loads((ROOT / "local/workspace.json").read_text())
    new = saved["replacement"]
    assert (
        fingerprint(FILES) == saved["before"]
        and fingerprint({**FILES, "glue": new}) == saved["after"]
    )
    result = {
        "suite": fingerprint(SUITE),
        "old": await evaluate(FILES["glue"]),
        "new": await evaluate(new),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
