"""Fresh release-extension tasks. The agent sees only the public portion."""

from experiments.field_trial.tasks import Case

CASES = {
    "cut": Case(
        "networkx",
        "swe",
        "networkx/algorithms/cutprofile.py",
        "networkx/algorithms/bridges.py",
        """def damage(G) accepts an undirected loop-free simple networkx.Graph. For every bridge return the number of unordered pairs of distinct vertices that were connected before deleting that bridge and disconnected after. Return a dict with frozenset of endpoints as key and the integer count as value. Nodes are arbitrary hashables. Support disconnected graphs and isolated vertices. Work in O(V+E), including a 7000-node path, without changing recursion limits.""",
        """import networkx as nx
from solution import damage
assert damage(nx.path_graph(3))=={frozenset((0,1)):2,frozenset((1,2)):2}
""",
        """import random
rng=random.Random(3017)
for n in range(13):
 for trial in range(4):
    g=nx.Graph()
    v=[(i,) if i%2 else str(i) for i in range(n)]
    g.add_nodes_from(v)
    g.add_edges_from((a,b) for i,a in enumerate(v) for b in v[i+1:] if rng.random()<0.22)
    h=g.copy()
    def total():
        return sum(len(x)*(len(x)-1)//2 for x in nx.connected_components(h))
    k=total()
    expected={}
    for a,b in g.edges():
        h.remove_edge(a,b)
        delta=k-total()
        if delta:expected[frozenset((a,b))]=delta
        h.add_edge(a,b)
    assert damage(g)==expected and nx.utils.graphs_equal(g,h)
n=7000
assert damage(nx.path_graph(n))=={frozenset((i-1,i)):i*(n-i) for i in range(1,n)}
""",
    ),
    "waves": Case(
        "networkx",
        "swe",
        "networkx/algorithms/parallel_steps.py",
        "networkx/algorithms/dag.py",
        """def schedule(G) takes a networkx.DiGraph. Node attribute cost is a positive integer duration, default 1. Return a dict mapping each node to a tuple (earliest possible start, latest possible start) for unlimited parallelism, time origin 0, and a common deadline equal to the earliest finish of the entire graph. An edge means finish before or at successor start. Return {} for empty input. Reject cycles by raising ValueError. Linear time. Paths up to 3000 vertices.""",
        """import networkx as nx
from solution import schedule
assert schedule(nx.DiGraph([(0,1),(0,2)]))=={0:(0,0),1:(1,1),2:(1,1)}
""",
        """import random
rng=random.Random(583)
for n in (0,1,6,9,13):
 for trial in range(5):
    vs=[(i,'a') if i%2 else i for i in range(n)]
    g=nx.DiGraph()
    for v in reversed(vs):g.add_node(v,cost=rng.randrange(1,8))
    g.add_edges_from((a,b) for i,a in enumerate(vs) for b in vs[i+1:] if rng.random()<.25)
    old=g.copy()
    paths=[[v] for v in vs]+[p for a in vs for b in vs if a!=b for p in nx.all_simple_paths(g,a,b)]
    def elapsed(p):return sum(g.nodes[v]['cost'] for v in p)
    end=max(map(elapsed,paths),default=0)
    expected={v:(max(elapsed(p[:-1]) for p in paths if p[-1]==v),end-max(elapsed(p) for p in paths if p[0]==v)) for v in vs}
    assert schedule(g)==expected and nx.utils.graphs_equal(g,old)
for g in (nx.DiGraph([(4,4)]),nx.DiGraph([(1,2),(2,3),(3,1)])):
    try:schedule(g)
    except ValueError:pass
    else:raise AssertionError
g=nx.path_graph(3000, create_using=nx.DiGraph)
assert schedule(g)=={i:(i,i) for i in g}
""",
    ),
    "rank": Case(
        "sklearn",
        "ml",
        "sklearn/metrics/within_auc.py",
        "sklearn/metrics/_ranking.py",
        """def concordance(y, score, group, weight) returns one float. Inputs are equal length 1D NumPy arrays of binary labels, finite scores, integer group identifiers and nonnegative finite weights. Compare every positive against every negative in its own group only. A win scores 1, equal scores 0.5. Weight each pair by the product of its two weights. Divide the weighted sum by total pair weight across all groups. Return 0 when there are no weighted pairs. Use O(n log n) time or better and linear storage even for many groups.""",
        """import numpy as np
from solution import concordance
assert concordance(np.array([1,0]),np.array([2.,1.]),np.array([1,1]),np.array([1.,1.]))==1
""",
        """rng=np.random.default_rng(6927)
for n in (0,1,5,45,103):
 for trial in range(6):
    y=rng.integers(0,2,n);s=rng.integers(0,5,n).astype(float);g=rng.integers(-2,3,n);w=rng.choice([0.,1.,.2,4.],n)
    originals=[x.copy() for x in (y,s,g,w)]
    pairs=[(i,j,w[i]*w[j]) for i in np.flatnonzero(y) for j in np.flatnonzero(y==0) if g[i]==g[j]]
    d=sum(m for _,_,m in pairs)
    target=sum(m*(1 if s[i]>s[j] else .5 if s[i]==s[j] else 0) for i,j,m in pairs)/d if d else 0
    out=concordance(y,s,g,w)
    assert np.isscalar(out) and abs(out-target)<1e-10
    for a,b in zip(originals,(y,s,g,w)): np.testing.assert_array_equal(a,b)
n=3000
assert abs(concordance(np.arange(n)%2,np.ones(n),np.zeros(n,int),np.ones(n))-.5)<1e-10
""",
    ),
    "pool": Case(
        "sklearn",
        "ml",
        "sklearn/metrics/pool_stats.py",
        "sklearn/metrics/_regression.py",
        """def pool(n, means, variances) merges per-batch summaries into (mean, population_variance) as two 1D NumPy arrays. n is a 1D nonnegative integer count array. means and variances are 2D float arrays with one row per batch and one column per feature. Input variances are population variances. Zero-size batches must be ignored, even when their statistics are NaN. Raise ValueError if total count is zero. Avoid cancellation for means near 1e12 separated by less than 10. Do not materialize samples.""",
        """import numpy as np
from solution import pool
m,v=pool(np.array([2,2]),np.array([[1.],[3.]]),np.array([[1.],[1.]]))
np.testing.assert_allclose(m,[2.]);np.testing.assert_allclose(v,[2.])
""",
        """from fractions import Fraction
rng=np.random.default_rng(419)
for n in (np.array([],int),np.array([0]),np.array([0,5,2,1]),np.array([2,3,7]),np.array([99,0,10001])):
 for offset in (0.,1.e12):
    x=offset+rng.integers(-9,9,(len(n),3))*.25
    v=rng.uniform(size=x.shape)
    x[n==0]=np.nan;v[n==0]=np.nan
    keep=[a.copy() for a in (n,x,v)]
    if not sum(n):
        try:pool(n,x,v)
        except ValueError:continue
        else:raise AssertionError
    mean,var=pool(n,x,v)
    assert isinstance(mean,np.ndarray) and isinstance(var,np.ndarray) and mean.shape==var.shape==(3,)
    for j in range(3):
        q=sum(Fraction(float(a))*int(k) for k,a in zip(n,x[:,j]) if k)/int(sum(n))
        t=sum((Fraction(float(b))+(Fraction(float(a))-q)**2)*int(k) for k,a,b in zip(n,x[:,j],v[:,j]) if k)/int(sum(n))
        assert abs(float(q)-mean[j])<=.00025 and abs(float(t)-var[j])<1e-9
    for a,b in zip(keep,(n,x,v)): np.testing.assert_array_equal(a,b)
""",
    ),
    "zip": Case(
        "lean",
        "lean",
        "Zip.txt",
        "src/Init/Data/List/Lemmas.lean",
        """theorem projectGoal (xs ys : List Nat) :
    (xs.zip ys).map Prod.fst = xs.take ys.length := by""",
        "",
        "",
    ),
}
