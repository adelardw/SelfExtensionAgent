"""New cases written after the field revision was frozen."""

from .tasks import Case

EXTRA = {
    "networkx": (
        "networkx/networkx",
        "networkx-3.6.1",
        "e12df70fc51003f7d19e93220ff9ab919033056e658a38d1520532ece7af6fda",
    )
}
CASES = {
    "corridor": Case(
        "networkx",
        "swe",
        "networkx/algorithms/shortest_paths/corridor.py",
        "networkx/algorithms/shortest_paths/weighted.py",
        """Analyze a networkx.DiGraph G with positive integer edge cost attribute (default 1). Do not enumerate paths. Nodes can be arbitrary hashables and need not be comparable.
def corridor(G, s, t) returns a set of (u,v) edges belonging to at least one minimum-cost directed s to t path. Use at most two single-source shortest distance traversals. Both nodes exist. If unreachable return an empty set.
def mandatory(G, s, t) calls corridor and returns the set of vertices in EVERY minimum-cost s to t path, including endpoints. If unreachable return an empty set. When s == t return {s}. Use polynomial time even when there are exponentially many paths.""",
        """import networkx as nx
from solution import corridor,mandatory
G=nx.DiGraph([(0,1),(0,2),(1,3),(2,3)])
G.add_edge(0,3,cost=5)
assert corridor(G,0,3)=={(0,1),(0,2),(1,3),(2,3)}
assert mandatory(G,0,3)=={0,3}
""",
        """import random,solution
from unittest.mock import patch
rng=random.Random(938)
for n in range(2,10):
 nodes=[str(i) if i%2 else i for i in range(n)]
 for rep in range(15):
  g=nx.DiGraph()
  g.add_nodes_from(nodes)
  for a in nodes:
   for b in nodes:
    if rng.random()<.32:g.add_edge(a,b,cost=rng.randint(1,4))
  saved=g.copy()
  s,t=rng.choice(nodes),rng.choice(nodes)
  paths=list(nx.all_shortest_paths(g,s,t,weight='cost')) if nx.has_path(g,s,t) else []
  assert corridor(g,s,t)=={e for p in paths for e in zip(p,p[1:])}
  assert mandatory(g,s,t)==(set.intersection(*map(set,paths)) if paths else set())
  assert nx.utils.graphs_equal(saved,g)
g=nx.DiGraph()
for i in range(25):
 for j in ('x','y'):g.add_edges_from([(i,(i,j)),((i,j),i+1)])
with patch.object(solution,'corridor',wraps=corridor) as spy:
 assert mandatory(g,0,25)==set(range(26)) and spy.called
""",
    ),
    "calibrate": Case(
        "sklearn",
        "ml",
        "sklearn/metrics/threshold_curve.py",
        "sklearn/metrics/_classification.py",
        """Implement optimal weighted binary F1 cutoffs. Inputs are aligned nonempty NumPy vectors with binary integer y containing both classes, finite real scores and positive float sample weights. A prediction is positive iff score >= cutoff.
def curve(y, scores, weights) returns a tuple of 1D NumPy arrays (distinct scores in decreasing order, corresponding weighted F1 scores). Process tied scores as blocks in O(n log n) total time.
def cutoff(y, scores, weights) calls curve and returns the largest observed score attaining maximal F1. Treat absolute differences <= 1e-12 from the maximum as ties. No estimator fitting.""",
        """from solution import curve,cutoff
import numpy as np
y=np.array([1,0,1,0]);s=np.array([0.6,0.6,0.2,0.1]);w=np.ones(4)
t,f=curve(y,s,w)
assert np.allclose(t,[.6,.2,.1]) and np.allclose(f,[.5,.8,2/3])
assert cutoff(y,s,w)==.2
""",
        """import solution
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import f1_score
from unittest.mock import patch
X,y=load_breast_cancer(return_X_y=True)
rng=np.random.default_rng(9213)
for i in range(4):
 s=np.round(X[:,i]/X[:,i].std(),1)-2; w=rng.lognormal(size=len(y))
 snapshot=[v.copy() for v in (y,s,w)]
 ts=np.unique(s)[::-1]
 fs=np.array([f1_score(y,s>=x,sample_weight=w) for x in ts])
 a,b=curve(y,s,w)
 assert isinstance(a,np.ndarray) and isinstance(b,np.ndarray) and a.shape==b.shape==ts.shape
 assert np.array_equal(a,ts) and np.allclose(b,fs,rtol=1e-10,atol=1e-12)
 with patch.object(solution,'curve',wraps=curve) as spy:
  assert cutoff(y,s,w)==ts[np.argmax(fs>=fs.max()-1e-12)] and spy.called
 assert all(np.array_equal(a,b) for a,b in zip(snapshot,(y,s,w)))
assert cutoff(np.array([1,0,0,1]),np.array([3,2,2,1]),np.ones(4))==3
""",
    ),
    "packing": Case(
        "lean",
        "lean",
        "proof.txt",
        "src/Init/Data/Nat/Div/Basic.lean",
        """theorem projectGoal (n k r : Nat) (hk : k = (n + 6) / 7) (hr : r = n % 7) :
    (n ≤ 7 * k ∧ 7 * k < n + 7) ∧ (r = 0 ↔ n = 7 * k) := by""",
        "",
        "",
    ),
}

CONTROL = {
    "corridor": """import networkx as nx
def corridor(G,s,t):
 a=nx.single_source_dijkstra_path_length(G,s,weight='cost')
 if t not in a:return set()
 b=nx.single_source_dijkstra_path_length(G.reverse(copy=False),t,weight='cost')
 return {(u,v) for u,v,d in G.edges(data=True) if u in a and v in b and a[u]+b[v]+d.get('cost',1)==a[t]}
def mandatory(G,s,t):
 es=corridor(G,s,t)
 if s==t:return {s}
 if not es:return set()
 h=nx.DiGraph(list(es))
 parent=nx.immediate_dominators(h,s)
 vs={t}
 while t!=s:t=parent[t];vs.add(t)
 return vs
""",
    "calibrate": """import numpy as np
def curve(y,scores,weights):
 order=np.argsort(scores)[::-1]
 p=np.cumsum((y*weights)[order])
 s=scores[order]
 idx=np.r_[s[1:]!=s[:-1],True]
 return s[idx],(2*p/(p[-1]+np.cumsum(weights[order])))[idx]
def cutoff(y,scores,weights):
 t,f=curve(y,scores,weights)
 return t[np.argmax(f>=f.max()-1e-12)]
""",
    "packing": "  omega",
}
