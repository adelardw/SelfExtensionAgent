"""New extension tasks. Only Case.goal(), public tests and upstream sources are released."""

from experiments.field_trial.tasks import Case

CASES = {
    "outage": Case(
        "networkx",
        "swe",
        "networkx/algorithms/outage_cost.py",
        "networkx/algorithms/bridges.py",
        """def outage(G) returns a dict for an undirected simple networkx.Graph, possibly disconnected, with arbitrary hashable nodes, no loops. Key every edge by frozenset of endpoints. Its value is the number of unordered pairs of distinct nodes that were connected before removing just that edge and become disconnected afterwards. Include zero values, do not modify G. You may use networkx.bridges to identify candidates. No complexity requirement.""",
        """import networkx as nx
from solution import outage
g=nx.Graph([(1,2),(2,3),(3,1),(3,4)])
assert outage(g)=={frozenset(e): (3 if 4 in e else 0) for e in g.edges}
""",
        """import random
from itertools import combinations
def check(g):
    before=set(g.edges)
    pairs=lambda graph:{frozenset(x) for c in nx.connected_components(graph) for x in combinations(c,2)}
    ref={}
    for e in before:
        h=g.copy()
        h.remove_edge(*e)
        ref[frozenset(e)]=len(pairs(g)-pairs(h))
    nodes=list(g)
    assert outage(g)==ref and before==set(g.edges) and list(g)==nodes
check(nx.Graph([(0,'x'),('y',(3,)),('z',0)]))
rng=random.Random(310)
for i in range(10):
    for j in range(6):
        check(nx.gnp_random_graph(i,rng.choice([.12,.28,.6]),seed=rng.randrange(9000)))
""",
    ),
    "target": Case(
        "sklearn",
        "ml",
        "sklearn/preprocessing/excluded_means.py",
        "sklearn/preprocessing/_target_encoder.py",
        """Implement grouped leakage-free target encoding for 1D NumPy arrays of equal length, x and group are integer labels and y is finite floating point.
def encode(x, y, group, alpha) returns a 1D float ndarray in original order. For row i discard EVERY row of its group, including i. Let m be the remaining target mean and S,n the sum and count among the remaining rows of category x[i]. Return (S+alpha*m)/(n+alpha), or m for zero denominator. alpha is finite and nonnegative. Raise ValueError if fewer than two groups or alpha negative.""",
        """import numpy as np
from solution import encode
np.testing.assert_allclose(encode(np.array([1,1,1]),np.array([2.,3.,7.]),np.arange(3),0),[5,4.5,2.5])
""",
        """rng=np.random.default_rng(108)
for n in (2,7,31):
    for a in (0.,0.35,8.):
        x=rng.integers(-2,4,n);y=rng.normal(size=n);g=np.arange(n)%3
        originals=[z.copy() for z in (x,y,g)]
        ref=[]
        for i in range(n):
            entries=[(u,v) for u,v,h in zip(x,y,g) if h!=g[i]]
            prior=sum(v for u,v in entries)/len(entries)
            hits=[v for u,v in entries if u==x[i]]
            ref.append((sum(hits)+a*prior)/(len(hits)+a) if hits else prior)
        out=encode(x,y,g,a)
        assert isinstance(out,np.ndarray) and out.shape==(n,) and out.dtype.kind=='f'
        np.testing.assert_allclose(out,ref,atol=1e-10)
        for z,old in zip((x,y,g),originals): np.testing.assert_array_equal(z,old)
for g,a in [(np.ones(3),1),(np.arange(3),-1),(np.array([]),0)]:
    try: encode(g,g.astype(float),g,a)
    except ValueError: pass
    else: raise AssertionError
""",
    ),
    "partition": Case(
        "lean",
        "lean",
        "Partition.txt",
        "src/Init/Data/List/Lemmas.lean",
        """theorem projectGoal (xs : List Nat) (p : Nat → Bool) :
    (xs.filter p).length + (xs.filter (fun x => !(p x))).length = xs.length := by""",
        "",
        "",
    ),
    "backfill": Case(
        "pandas",
        "swe",
        "pandas/core/reshape/asof_positions.py",
        "pandas/core/reshape/merge.py",
        """def previous(events, queries, lag) accepts two pandas DataFrames with columns group (string) and t (int), no missing values. Both may be unsorted with duplicate indexes. For each query return the zero-based positional index in events of the latest strictly earlier event in the same group with time gap at most lag. On ties use the last input position. Return -1 if absent. lag is a nonnegative integer. Result is a 1D np.intp array in query order. Empty frames valid. You can use pd.merge_asof for nonempty joins.""",
        """import numpy as np
import pandas as pd
from solution import previous
e=pd.DataFrame({'group':['a','a','b'],'t':[1,4,5]})
q=pd.DataFrame({'group':['a','a','b'],'t':[4,5,8]})
np.testing.assert_array_equal(previous(e,q,3),[0,1,2])
""",
        """rng=np.random.default_rng(220)
def frame(n):
    return pd.DataFrame({'group':rng.choice(list('abc'),n),'t':rng.integers(-4,5,n)},index=rng.integers(0,3,n))
for n,m in [(0,9),(9,0),(0,0),(15,18),(43,27)]:
    for lag in (0,1,3,20):
        e,q=frame(n),frame(m)
        save=e.copy(),q.copy()
        expected=[max(((s,i) for i,(h,s) in enumerate(e.itertuples(index=False,name=None)) if a==h and 0<t-s<=lag),default=(0,-1))[1] for a,t in q.itertuples(index=False,name=None)]
        result=previous(e,q,lag)
        assert isinstance(result,np.ndarray) and result.dtype==np.intp
        np.testing.assert_array_equal(result,expected)
        pd.testing.assert_frame_equal(e,save[0]);pd.testing.assert_frame_equal(q,save[1])
""",
    ),
    "ranking": Case(
        "sklearn",
        "ml",
        "sklearn/metrics/tied_precision.py",
        "sklearn/metrics/_ranking.py",
        """def macro_at_k(y, scores, groups, k) takes equal-length 1D NumPy arrays of binary integer labels, finite float scores and integer query group IDs. Return the unweighted mean of per-group expected precision at k. Rank highest score first, break ties uniformly at random within equal scores. For short groups divide by actual displayed count min(k, group size). Calculate expectation analytically, no sampling or permutation enumeration. Empty input returns 0.0. k is a positive integer.""",
        """import numpy as np
from solution import macro_at_k
assert abs(macro_at_k(np.array([0,1,1]),np.array([.2,.9,.4]),np.array([0,0,1]),1)-1)<1e-8
""",
        """from itertools import permutations
rng=np.random.default_rng(905)
for n in (0,3,6,9,13):
    for k in (1,2,3,9):
        g=rng.permutation(np.arange(n)%3)
        y=rng.integers(0,2,n)
        scores=rng.integers(-1,2,n).astype(float)
        inputs=[u.copy() for u in (y,scores,g)]
        means=[]
        for group in np.unique(g):
            ids=np.flatnonzero(g==group)
            orders=[p for p in permutations(ids) if all(scores[i]>=scores[j] for i,j in zip(p,p[1:]))]
            means.append(np.mean([np.mean(y[list(p[:k])]) for p in orders]))
        actual=macro_at_k(y,scores,g,k)
        assert np.isscalar(actual)
        np.testing.assert_allclose(actual,np.mean(means) if means else 0.,atol=1e-10)
        for z,old in zip((y,scores,g),inputs): np.testing.assert_array_equal(z,old)
""",
    ),
    "stride": Case(
        "lean",
        "lean",
        "Stride.txt",
        "src/Init/Data/Nat/Div/Basic.lean",
        """theorem projectGoal (n k : Nat) (_hk : 0 < k) :
    (n / k + 1) * k - n = k - n % k := by""",
        "",
        "",
    ),
}
