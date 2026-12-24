"""Private grader controls. Never installed into any project being solved."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.field_trial.checks import grade
from experiments.field_trial.sources import tree

from .cases import CASES

GOOD = {
    "outage": """import networkx as nx
def outage(G):
    out={frozenset(e):0 for e in G.edges}
    for i,j in nx.bridges(G):
        g=G.copy()
        g.remove_edge(i,j)
        out[frozenset((i,j))]=len(nx.node_connected_component(g,i))*len(nx.node_connected_component(g,j))
    return out
""",
    "target": """import numpy as np
def encode(x,y,group,alpha):
    if alpha<0 or len(set(group))<2: raise ValueError()
    v=np.empty(len(x))
    for k in set(group):
        train=group!=k
        for z in set(x[~train]):
            a=y[train & (x==z)]
            v[(~train)&(x==z)]=(a.sum()+alpha*y[train].mean())/(len(a)+alpha) if len(a) else y[train].mean()
    return v
""",
    "backfill": """import numpy as np
import pandas as pd
def previous(events,queries,lag):
    if events.empty or queries.empty: return np.full(len(queries),-1,dtype=np.intp)
    def clean(x,col):return x.assign(**{col:np.arange(len(x))}).sort_values('t',kind='stable')
    m=pd.merge_asof(clean(queries,'i'),clean(events,'j'),on='t',by='group',tolerance=lag,allow_exact_matches=False)
    return m.sort_values('i').j.fillna(-1).to_numpy(dtype=np.intp)
""",
    "ranking": """def macro_at_k(y,scores,groups,k):
    total=0.
    for g in set(groups):
        q=y[groups==g]
        s=scores[groups==g]
        for a,b in zip(q,s):
            total+=a*min(1,max(0,k-sum(s>b))/sum(s==b))/min(len(q),k)
    return total/max(1,len(set(groups)))
""",
    "partition": """  induction xs with
  | nil => simp
  | cons x xs ih =>
    cases h : p x <;> simp [h] <;> omega
""",
    "stride": """  have h := Nat.div_add_mod n k
  rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (n / k) k]
  omega
""",
}
BAD = {
    "outage": (
        "len(nx.node_connected_component(g,j))",
        "(len(g)-len(nx.node_connected_component(g,i)))",
    ),
    "target": (
        "train=group!=k",
        "train=group!=k if len(set(group))==len(x) else np.ones(len(x),dtype=bool)",
    ),
    "ranking": ("min(1,max(0,k-sum(s>b))/sum(s==b))", "int(sum(s>b)<k)"),
}
BAD["backfill"] = ("return m.sort_values('i').j", "return m.j")


async def check():
    with TemporaryDirectory() as d:
        path = Path(d).resolve()
        for key, c in CASES.items():
            assert (tree(c.repo) / c.reference).is_file()
            assert not (tree(c.repo) / c.target).exists()
            ok = await grade(c, GOOD[key], True, path)
            if not ok["ok"]:
                raise RuntimeError((key, ok))
            bad = GOOD[key].replace(*BAD[key]) if key in BAD else "  rfl"
            if key in BAD:
                assert (await grade(c, bad, False, path))["ok"], key
            assert not (await grade(c, bad, True, path))["ok"], key
            print(key, "controls ok", flush=True)


if __name__ == "__main__":
    asyncio.run(check())
