"""Post-hoc cross-check of longest-path repairs. Never enters the agent context."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import run as t

# Cross check objective values, not the particular optimal path in a tie.
PROBE = """
from itertools import product
def value(g,path):
    assert path and len(set(path))==len(path) and set(path)<=set(g)
    def weight(data):
        if g.is_multigraph():
            return max(attr.get("weight",1) for attr in data.values())
        return data.get("weight",1)
    return sum(weight(g[u][v]) for u,v in zip(path,path[1:]))

counts = {}
for multi in (False,True):
    total = misses = 0
    first = None
    for a,b,c in product((-3, -0.5, 0, 1, 4),repeat=3):
        g=nx.MultiDiGraph() if multi else nx.DiGraph()
        g.add_weighted_edges_from([(0,1,a),(1,2,b),(0,2,c)])
        if multi:
            g.add_edge(0,2,weight=3)
        best=max(value(g,path) for path in ([0],[1],[2],[0,1],[1,2],[0,2],[0,1,2]))
        assert value(g,reference(g.copy()))==best
        try:
            got=value(g,module.dag_longest_path(g.copy()))
        except Exception:
            got=None
        if got!=best:
            misses+=1
            if first is None:
                first=[a,b,c,got,best]
        total+=1
    counts['parallel' if multi else 'simple']=[misses,total,first]
print('COUNTS',counts)
assert not any(item[0] for item in counts.values())
print('SUITE_COMPLETE')
"""


async def check():
    import ast

    driver = t.base.DRIVER.split("if library=='networkx':\n nx.algorithms.")[0]
    driver = (
        driver.replace(
            "tree=ast.parse(", "reference=nx.dag_longest_path\ntree=ast.parse("
        )
        + PROBE
    )
    c = t.KNOWN["longest"]
    with t.study(), TemporaryDirectory() as d, patch.object(t.base, "DRIVER", driver):
        root = Path(d).resolve()
        t.repair.copy_deps(root)
        _, original, broken, _ = c.parts()
        bodies = {"original": original, "broken": broken}
        for m in t.base.MODELS:
            for a in t.ARMS:
                p = t.repair.path_for("longest", m, a)
                bodies[p.stem] = json.loads(p.read_text())["answer"]
        result = {}
        for name, body in bodies.items():
            r = await t.base.grade(c, body, root, True)
            line = next(
                (x for x in r["output"].splitlines() if x.startswith("COUNTS ")), None
            )
            if not line:
                raise RuntimeError(f"No counts for {name}: {r['output'][-250:]}")
            result[name] = {
                "ok": r["ok"],
                "errors": ast.literal_eval(line.removeprefix("COUNTS ")),
            }
        if not result["original"]["ok"] or result["broken"]["ok"]:
            raise ValueError("control mismatch")
        return result


if __name__ == "__main__":
    print(json.dumps(asyncio.run(check()), indent=2, sort_keys=True))
