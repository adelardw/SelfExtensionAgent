"""Post-hoc scaling check for the paired clustering score. Does not rescore the trial."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import run as t
from .probes import COMMON, END

SCALE = """
failed_sizes=[]
for n in (32,1024,32768,65536,131072):
    x=[0]*n
    before=errors
    check((x,x),1.0)
    if errors>before:
        failed_sizes.append(n)
print('SIZES', json.dumps(failed_sizes))
"""


async def main():
    case = t.NEW["pairwise"]
    header = t.prior._driver.split("if library=='networkx':\n nx.algorithms.")[0]
    driver = (
        header.replace("adjusted_rand_score", "fowlkes_mallows_score")
        + COMMON
        + SCALE
        + END
    )
    with t.study(), TemporaryDirectory() as d, patch.object(t.base, "DRIVER", driver):
        root = Path(d).resolve()
        t.repair.copy_deps(root)
        _, original, broken, _ = case.parts()
        bodies = {"original": original, "broken": broken}
        for path in sorted(t.ROOT.glob("pairwise-*.json")):
            bodies[path.stem] = json.loads(path.read_text())["answer"]
        seen = {}
        for body in dict.fromkeys(bodies.values()):
            r = await t.base.grade(case, body, root, True)
            (sizes,) = [
                json.loads(line[6:])
                for line in r["output"].splitlines()
                if line.startswith("SIZES ")
            ]
            if r["ok"] != (not sizes):
                raise ValueError("Invalid scale result")
            seen[body] = sizes
        if seen[original]:
            raise ValueError("Reference failed")
        return {key: seen[body] for key, body in bodies.items()}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(main()), indent=2))
