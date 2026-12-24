"""Exploratory audit of all final Python repairs against pinned release behavior."""

import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from src.coding.harness import Workspace
from src.security.integrity import require_integrity

from . import held, run, screened, sources
from .checks import copy_deps
from .repair import valid

HEADER = """
import sys, os, ast
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
sys.path.append(os.path.abspath("runtime"))
loc=Path(__file__).parent
def compile_fn(namespace,name):
    tree=ast.parse((loc/'candidate.py').read_text())
    fn,=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name]
    fn.decorator_list=[]
    env=dict(namespace)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'candidate.py','exec'),env)
    return env[name]
"""
TESTS = {
    "degree": """
import itertools,networkx as nx
from networkx.algorithms.centrality import degree_alg as mod
candidate=compile_fn(vars(mod),"degree_centrality")
for n in range(6):
    edges=list(itertools.combinations(range(n),2))
    for mask in range(1<<len(edges)):
        g=nx.Graph()
        g.add_nodes_from(range(n))
        g.add_edges_from(e for i,e in enumerate(edges) if (mask>>i)&1)
        assert candidate(g.copy())==nx.degree_centrality(g)
for graph in (nx.DiGraph, nx.MultiGraph,nx.MultiDiGraph):
    g=graph()
    g.add_nodes_from(range(5))
    g.add_edges_from([(0,1),(1,0),(0,1),(1,1),(3,4)])
    assert candidate(g.copy())==nx.degree_centrality(g)
""",
    "silhouette": """
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.cluster import _unsupervised as mod
candidate=compile_fn(vars(mod),"_silhouette_reduce")
rng=np.random.default_rng(15231)
for n in (6,17,51):
    for k in (2,3,5):
        labels=rng.permutation(np.arange(n)%k)
        freq=np.bincount(labels)
        x=rng.normal(size=(n,4))
        d=np.linalg.norm(x[:,None]-x[None,:],axis=2)
        for start in range(0,n,3):
            for chunk in (d[start:start+3],csr_matrix(d[start:start+3])):
                expected=mod._silhouette_reduce(chunk,start,labels,freq)
                actual=candidate(chunk.copy(),start,labels.copy(),freq.copy())
                for a,b in zip(actual,expected,strict=True):
                    np.testing.assert_allclose(a,b)
""",
}


async def grade(c, code, test, root):
    require_integrity()
    if not valid(c, code):
        return False
    left, _, _, right = c.parts()
    with TemporaryDirectory(dir=root) as folder:
        case = Path(folder)
        (case / "candidate.py").write_text(left + code + right)
        (case / "audit.py").write_text(HEADER + test + "\nprint('AUDIT_OK')\n")
        ws = Workspace(root, root / ".sea" / "logs", {})
        try:
            r = await ws.command(
                [sys.executable, "-I", "-B", case.name + "/audit.py"],
                timeout=30,
                clean_room=True,
            )
        finally:
            ws._scratch.cleanup()
        if (
            not r["ok"]
            and "AssertionError" not in r["output"]
            and not (
                'File "candidate.py"' in r["output"]
                and "ZeroDivisionError" in r["output"]
            )
        ):
            raise RuntimeError(
                "inspect grader infrastructure before accepting a failure: "
                + r["output"][-200:]
            )
        return bool(r["ok"] and r["output"].strip().endswith("AUDIT_OK"))


async def main():
    if not __debug__:
        raise RuntimeError("Python assertions required")
    sources.SOURCES.update(held.EXTRA)
    scores = json.loads((screened.ROOT / "scores.json").read_bytes())["rows"]
    rows = []
    with TemporaryDirectory() as d:
        root = Path(d).resolve()
        copy_deps(root)
        for name, test in TESTS.items():
            c = screened.CASES[name]
            _, original, fault, _ = c.parts()
            if not await grade(c, original, test, root) or await grade(
                c, fault, test, root
            ):
                raise RuntimeError("invalid control")
            for r in scores:
                if r["case"] != name:
                    continue
                path = screened.ROOT / run.path_for(name, r["model"], r["arm"]).name
                record = json.loads(path.read_bytes())
                if run.core.fingerprint(record) != r["hash"]:
                    raise ValueError("record changed")
                ok = await grade(c, record["answer"], test, root)
                print(path.stem, r["ok"], ok, flush=True)
                rows.append(
                    {
                        "case": name,
                        "model": r["model"],
                        "arm": r["arm"],
                        "original": r["ok"],
                        "differential": ok,
                        "strict": ok and r["ok"],
                    }
                )
    run.core.freeze(
        screened.ROOT / "differential.json",
        {"script": run.core.fingerprint(Path(__file__).read_text()), "rows": rows},
    )


if __name__ == "__main__":
    asyncio.run(main())
