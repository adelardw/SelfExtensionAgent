"""Private grader controls created after grading. Never passed to a model."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from .run import CASES, projects

CONTROLS = {
    "zip": """  induction xs generalizing ys with
  | nil => simp
  | cons x xs ih =>
    cases ys with
    | nil => simp
    | cons y ys => simp [ih]
""",
    "waves": """import networkx as nx
def schedule(G):
    if not nx.is_directed_acyclic_graph(G): raise ValueError
    ts=list(nx.topological_sort(G))
    c={v:G.nodes[v].get('cost',1) for v in G}
    a,b={},{}
    for v in ts: a[v]=max((a[u]+c[u] for u in G.pred[v]),default=0)
    end=max((a[v]+c[v] for v in G),default=0)
    for v in reversed(ts): b[v]=min((b[u] for u in G[v]),default=end)-c[v]
    return {v:(a[v],b[v]) for v in G}
""",
    "cut": """import networkx as nx
def damage(G):
    bridges=set(map(frozenset,nx.bridges(G)))
    d={}
    for comp in nx.connected_components(G):
        edges=list(nx.dfs_edges(G,next(iter(comp))))
        count={x:1 for x in comp}
        for u,v in reversed(edges):
            n=count[v]
            count[u]+=n
            key=frozenset((u,v))
            if key in bridges: d[key]=n*(len(comp)-n)
    return d
""",
    "pool": """import numpy as np
def pool(n,means,variances):
    keep=n>0
    if not np.any(keep):raise ValueError
    w=n[keep].astype(float)
    ref=means[keep][0]
    x=means[keep]-ref
    offset=np.average(x,axis=0,weights=w)
    return ref+offset,np.average(variances[keep]+(x-offset)**2,axis=0,weights=w)
""",
    "rank": """def concordance(y,score,group,weight):
    from itertools import groupby
    num=den=0.
    for _,rows in groupby(sorted(zip(group,score,y,weight)),key=lambda t:t[0]):
        neg=pos=0.
        for _,xs in groupby(rows,key=lambda t:t[1]):
            s=[0.,0.]
            for _,_,label,w in xs:s[int(label)]+=w
            num+=s[1]*(neg+.5*s[0])
            neg+=s[0]
            pos+=s[1]
        den+=pos*neg
    return float(num/den) if den else 0.
""",
}


async def test_controls():
    for key, c in CASES.items():
        for expected, body in (
            (True, CONTROLS[key]),
            (False, "  exact rfl" if key == "zip" else "raise AssertionError"),
        ):
            with TemporaryDirectory() as d:
                result = await projects.graded(c, body, True, Path(d).resolve())
                if result["ok"] is not expected:
                    raise RuntimeError(key, result["output"][-500:])
        print(key, "ok", flush=True)


if __name__ == "__main__":
    asyncio.run(test_controls())
