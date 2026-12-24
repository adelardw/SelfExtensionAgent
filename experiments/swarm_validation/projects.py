"""Fresh release extensions through the end-to-end harness, independent of the graph panel."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.decision_trial import run, score
from experiments.decision_trial.ml_runtime import WithDeps
from experiments.field_trial.checks import copy_deps, grade
from experiments.field_trial.tasks import Case

HERE = Path(__file__).parent / "projects"
MODELS = [
    ("qwen/qwen3.5-9b", "primeintellect/bf16"),
    ("mistralai/ministral-3b-2512", "mistral"),
]
CASES = {
    "boundary": Case(
        "networkx",
        "swe",
        "networkx/algorithms/dag_boundary.py",
        "networkx/algorithms/dag.py",
        """def boundary(G) returns a dict for a directed simple acyclic networkx.DiGraph. For every node v, map v to the set of all sink nodes reachable from v (including v itself for sinks). Arbitrary hashable labels. Reject cycles by raising ValueError. Support paths of length 2000. No mutation.""",
        """import networkx as nx
from solution import boundary
assert boundary(nx.DiGraph([(0,1),(0,2)]))=={0:{1,2},1:{1},2:{2}}
""",
        """import random
rng=random.Random(741)
for n in (0,1,7,23):
    g=nx.DiGraph()
    nodes=[('x',j) if j%2 else j for j in range(n)]
    g.add_nodes_from(nodes)
    g.add_edges_from((v,w) for j,v in enumerate(nodes) for w in nodes[j+1:] if rng.random()<.2)
    old=g.copy()
    ref={v:{w for w in nodes if not g.out_degree(w) and nx.has_path(g,v,w)} for v in nodes}
    assert boundary(g)==ref and nx.utils.graphs_equal(old,g)
g=nx.path_graph(2001,create_using=nx.DiGraph)
assert boundary(g)=={i:{2000} for i in g}
for edges in [[(1,1)],[(1,2),(2,3),(3,1)]]:
    try: boundary(nx.DiGraph(edges))
    except ValueError: pass
    else: raise AssertionError
""",
    ),
    "calibration": Case(
        "sklearn",
        "ml",
        "sklearn/metrics/group_calibration.py",
        "sklearn/metrics/_regression.py",
        """def calibration(y, p, g, bins) takes equally sized 1D NumPy arrays of binary labels, finite probabilities in [0,1], integer group ids, and a positive integer bins. For each group separately compute expected calibration error, then return the unweighted mean over groups as float. Bin index min(int(p*bins),bins-1). Group ECE is the sum over nonempty bins of absolute difference between mean label and mean probability times fraction of the group in that bin. Return 0.0 on empty arrays.""",
        """import numpy as np
from solution import calibration
assert abs(calibration(np.array([1,0]),np.array([.8,.4]),np.array([0,0]),2)-.3)<1e-10
""",
        """import math
rng=np.random.default_rng(1168)
for n in (0,1,11,101):
    for k in (1,2,4,50):
        g=rng.integers(-2,3,n)
        p=rng.choice([0.,.25,.5,.75,1.,.04,.98],n)
        y=rng.integers(0,2,n)
        ref=[]
        for group in set(g):
            sums=[0.]*k
            for a,b,h in zip(y,p,g):
                if group==h: sums[min(math.floor(b*k),k-1)]+=a-b
            ref.append(sum(map(abs,sums))/sum(g==group))
        keep=[x.copy() for x in (y,p,g)]
        value=calibration(y,p,g,k)
        assert np.isscalar(value) and abs(value-sum(ref)/max(1,len(ref)))<1e-10
        for a,b in zip(keep,(y,p,g)): np.testing.assert_array_equal(a,b)
""",
    ),
    "flip": Case(
        "lean",
        "lean",
        "Flip.txt",
        "src/Init/Data/List/Lemmas.lean",
        """theorem projectGoal (xs ys : List Nat) :
    (xs.reverse ++ ys).reverse = ys.reverse ++ xs := by""",
        "",
        "",
    ),
}
GOOD = {
    "boundary": """import networkx as nx
def boundary(G):
    if not nx.is_directed_acyclic_graph(G): raise ValueError
    out={}
    for v in reversed(list(nx.topological_sort(G))):
        out[v]=set().union(*(out[w] for w in G[v])) if G[v] else {v}
    return out
""",
    "calibration": """import numpy as np
def calibration(y,p,g,bins):
    def group(a):
        mask=g==a
        return abs(np.bincount(np.minimum((p[mask]*bins).astype(int),bins-1),weights=(y-p)[mask])).sum()/mask.sum()
    return float(np.mean([group(a) for a in np.unique(g)])) if len(y) else 0.
""",
    "flip": "  simp",
}
BAD = {
    "boundary": "def boundary(G): return {v:set(G[v]) or {v} for v in G}",
    "calibration": "def calibration(y,p,g,bins): return .3",
    "flip": "  rfl",
}


async def controls():
    for key, c in CASES.items():
        assert (run.sources.tree(c.repo) / c.reference).is_file()
        assert not (run.sources.tree(c.repo) / c.target).exists()
        with TemporaryDirectory() as d:
            root = Path(d).resolve()
            if c.domain == "ml":
                copy_deps(root)
            verdicts = []
            for body, hidden in (
                (GOOD[key], False),
                (GOOD[key], True),
                (BAD[key], False),
                (BAD[key], True),
            ):
                res = await grade(c, body, hidden, root)
                verdicts.append(res["ok"])
                if body == GOOD[key] and not res["ok"]:
                    print(res["output"][-300:])
            print(key, verdicts, flush=True)
            if verdicts != [True, True, key != "flip", False]:
                raise RuntimeError("Controls failed")


async def graded(c, code, hidden, runtime):
    if c.domain == "ml":
        copy_deps(runtime)
    return await grade(c, code, hidden, runtime)


def manifest():
    base = run.manifest()
    base.update(
        scripts={
            **base["scripts"],
            "projects": run.F(Path(__file__).read_text()),
            "ml_runtime": run.F(
                Path(run.__file__).with_name("ml_runtime.py").read_text()
            ),
        },
        comparison="Three new tasks. Two fixed endpoints. No subject training. Independent projects, single and swarm. No pooled confirmatory inference.",
    )
    return base


async def launch(i):
    async with slots:
        job = run.jobs()[i]
        if run.name_for(*job).exists():
            return
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "experiments.swarm_validation.projects", "one", str(i)
        )
        if await proc.wait():
            raise RuntimeError(job)


async def live():
    await asyncio.gather(*(launch(i) for i in range(len(run.jobs()))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("freeze", "live", "one", "score"))
    p.add_argument("index", type=int, nargs="?")
    args = p.parse_args()
    slots = asyncio.Semaphore(3)
    (HERE / "runs").mkdir(parents=True, exist_ok=True)
    file = HERE / "manifest.json"
    with (
        patch.multiple(run, CASES=CASES, MODELS=MODELS, RUNS=HERE / "runs"),
        patch.multiple(
            score,
            CASES=CASES,
            MODELS=MODELS,
            HERE=HERE,
            manifest=manifest,
            grade=graded,
        ),
    ):
        if args.action == "freeze":
            asyncio.run(controls())
            run.core.freeze(file, manifest())
        elif json.loads(file.read_text()) != json.loads(json.dumps(manifest())):
            raise RuntimeError("Manifest mismatch")
        elif args.action == "one":
            job = run.jobs()[args.index]
            with patch.object(
                run, "Lab", WithDeps if CASES[job[0]].domain == "ml" else run.Lab
            ):
                asyncio.run(run.solve(*job))
        elif args.action == "live":
            asyncio.run(live())
        else:
            asyncio.run(score.main())
