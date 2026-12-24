"""Secondary independent checks. No access by workers, no change to the primary score."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.repair_ledger.probes import COMMON, END, PARTITIONS

from . import run as t

CLOSURE = """
for size in (1,2,3):
    edges=list(product(range(size), repeat=2))
    for mask in range(1<<len(edges)):
        graph=nx.DiGraph()
        graph.add_nodes_from(range(size))
        graph.add_edges_from(edge for i,edge in enumerate(edges) if mask>>i&1)
        reach=set(graph.edges)
        for k in range(size):
            reach.update((i,j) for i in range(size) for j in range(size) if (i,k) in reach and (k,j) in reach)
        for mode in (None,False,True):
            total+=1
            expected=set(reach)
            if mode is True: expected.update((i,i) for i in range(size))
            if mode is None: expected={e for e in reach if e[0]!=e[1] or graph.has_edge(*e)}
            try:
                result=module.transitive_closure(graph.copy(),reflexive=mode)
                ok=set(result)==set(graph) and set(result.edges)==expected
            except Exception:
                ok=False
            errors+=int(not ok)
"""
AGREEMENT = (
    PARTITIONS.split("def entropy")[0]
    + """
for n in range(1,6):
    for x,y in product(partitions(n), repeat=2):
        a,b=pairs(x),pairs(y)
        check((x,y),1.0 if n<2 else 1-len(a^b)/(n*(n-1)//2))
"""
)


async def main():
    with t.study(), TemporaryDirectory() as d:
        runtime = Path(d).resolve()
        t.repair.copy_deps(runtime)
        results = {}
        for name, case in t.CASES.items():
            header = t.t.prior._driver.split(
                "if library=='networkx':\n nx.algorithms."
            )[0]
            if name == "closure":
                driver = (
                    header.replace("dag_longest_path", "transitive_closure").replace(
                        "fn.decorator_list[:1]", "[]"
                    )
                    + COMMON
                    + CLOSURE
                    + END
                )
            else:
                driver = (
                    header.replace("adjusted_rand_score", "rand_score")
                    + COMMON
                    + AGREEMENT
                    + END
                )
            _, original, broken, _ = case.parts()
            proposals = {"original": original, "broken": broken}
            for model in t.base.MODELS:
                for arm in t.ARMS:
                    path = t.repair.path_for(name, model, arm)
                    proposals[path.stem] = json.loads(path.read_text())["answer"]
            seen = {}
            with patch.object(t.base, "DRIVER", driver):
                for body in dict.fromkeys(proposals.values()):
                    result = await t.base.grade(case, body, runtime, True)
                    (counts,) = [
                        json.loads(line[6:])
                        for line in result["output"].splitlines()
                        if line.startswith("PROBE ")
                    ]
                    n, errors = counts
                    if (
                        n != {"closure": 1590, "agreement": 2959}[name]
                        or not 0 <= errors <= n
                        or result["ok"] != (errors == 0)
                    ):
                        raise ValueError(f"probe failure {name} {counts}")
                    seen[body] = {"n": n, "errors": errors}
            if seen[original]["errors"] or not seen[broken]["errors"]:
                raise ValueError("Invalid controls")
            results[name] = {key: seen[body] for key, body in proposals.items()}
        return results


if __name__ == "__main__":
    print(json.dumps(asyncio.run(main()), indent=2, sort_keys=True))
