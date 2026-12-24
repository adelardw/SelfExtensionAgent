"""Extra finite-domain diagnostics. Never visible to live runs and never used to rescore."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import run as t

COMMON = """
from itertools import product, combinations, permutations
from math import gcd, sqrt, log, isclose
import json
errors = total = 0
def check(args, expected, **kwargs):
    global total, errors
    total += 1
    try:
        actual = getattr(module,target)(*args, **kwargs)
        if isinstance(expected, tuple):
            ok = len(expected)==len(actual) and all(isclose(float(a),b,abs_tol=1e-10,rel_tol=1e-10) for a,b in zip(actual,expected))
        elif isinstance(expected,bool):
            ok = type(actual) is bool and actual == expected
        else:
            ok = isclose(float(actual),expected,abs_tol=1e-10,rel_tol=1e-10)
    except Exception:
        ok=False
    errors+=int(not ok)
"""
GRAPH = """
for n in range(1,4):
    nodes=range(n)
    edges=list(product(nodes,repeat=2))
    for mask in range(1<<len(edges)):
        graph=nx.DiGraph()
        graph.add_nodes_from(nodes)
        graph.add_edges_from(e for i,e in enumerate(edges) if (mask>>i)&1)
        if not nx.is_strongly_connected(graph): continue
        period=0
        for size in range(1,n+1):
            for path in permutations(nodes,size):
                if all(graph.has_edge(path[i-1],path[i]) for i in range(size)):
                    period=gcd(period,size)
                    break
        check((graph,),period==1)
"""
PARTITIONS = """
def partitions(n, seen=(0,)):
    if len(seen)==n:
        yield seen
        return
    for v in range(max(seen)+2):
        yield from partitions(n,seen+(v,))
def pairs(x):
    return {(i,j) for i,j in combinations(range(len(x)),2) if x[i]==x[j]}
def entropy(x):
    probabilities=[x.count(k)/len(x) for k in set(x)]
    return -sum(p*log(p) for p in probabilities)
for n in range(1,5):
    for x,y in product(partitions(n), repeat=2):
        if target=='fowlkes_mallows_score':
            a,b=pairs(x),pairs(y)
            expected=len(a&b)/sqrt(len(a)*len(b)) if a and b else 0.0
            check((x,y),expected)
        else:
            ex,ey=entropy(x),entropy(y)
            mi=ex+ey-entropy(tuple(zip(x,y)))
            h=mi/ex if ex else 1.0
            c=mi/ey if ey else 1.0
            if abs(mi)<1e-12 and ex and ey: h=c=0.0
            for beta in (0.25,1.0,4.0):
                v=(1+beta)*h*c/(beta*h+c) if h+c else 0.0
                check((x,y),(h,c,v),beta=beta)
"""
END = """
print('PROBE',json.dumps([total,errors]))
assert total and not errors
print('SUITE_COMPLETE')
"""
TARGETS = {
    "period": "is_aperiodic",
    "pairwise": "fowlkes_mallows_score",
    "measure": "homogeneity_completeness_v_measure",
}


async def evaluate(controls=False):
    results = {}
    with t.study(), TemporaryDirectory() as d:
        root = Path(d).resolve()
        t.repair.copy_deps(root)
        for key, target in TARGETS.items():
            case = t.CASES[key]
            header = t.prior._driver.split("if library=='networkx':\n nx.algorithms.")[
                0
            ]
            driver = (
                header.replace("dag_longest_path", target)
                .replace("adjusted_rand_score", target)
                .replace("fn.decorator_list[:1]", "[]")
            )
            driver += COMMON + (GRAPH if key == "period" else PARTITIONS) + END
            _, original, broken, _ = case.parts()
            proposals = {"original": original, "broken": broken}
            if not controls:
                for m, a in ((m, a) for m in t.base.MODELS for a in t.ARMS):
                    file = t.repair.path_for(key, m, a)
                    proposals[file.stem] = json.loads(file.read_text())["answer"]
            results[key] = {}
            seen = {}
            with patch.object(t.base, "DRIVER", driver):
                for name, body in proposals.items():
                    if body not in seen:
                        r = await t.base.grade(case, body, root, True)
                        counts = [
                            json.loads(line[6:])
                            for line in r["output"].splitlines()
                            if line.startswith("PROBE ")
                        ]
                        if len(counts) != 1:
                            raise ValueError(
                                f"{key} {name} has no unique diagnostic result"
                            )
                        n, misses = counts[0]
                        if not (0 <= misses <= n and n and r["ok"] == (misses == 0)):
                            raise ValueError("invalid counts")
                        seen[body] = {"n": n, "errors": misses}
                    results[key][name] = seen[body]
            if (
                results[key]["original"]["errors"]
                or not results[key]["broken"]["errors"]
            ):
                raise ValueError("control failure")
    return results


if __name__ == "__main__":
    import sys

    print(
        json.dumps(
            asyncio.run(evaluate("--controls" in sys.argv)), indent=2, sort_keys=True
        )
    )
