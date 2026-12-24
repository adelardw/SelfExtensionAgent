"""Fresh release-extension tasks. The agent sees the goal and public checks only."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    repo: str
    domain: str
    target: str
    reference: str
    specification: str
    public: str
    hidden: str

    def goal(self):
        if self.domain == "lean":
            return f"""Prove the Lean 4 theorem below with import Std and open Std already in scope.
Reference source: {self.reference}. Create {self.target} containing only the indented tactic body (two initial spaces). No header, imports, admissions or commands. Run check public, then finish. Only that file may change.
{self.specification}"""
        return f"""Extend this {self.repo} source release. Create {self.target} as an importable Python module. Reference: {self.reference}. Only the new file may change. Public tests in public.py. Run check public and finish. Use NumPy, the standard library and {self.repo}. No input mutation.
{self.specification}"""


CASES = {
    "components": Case(
        "sympy",
        "swe",
        "sympy/utilities/dependency_layers.py",
        "sympy/utilities/iterables.py",
        """Build parallel dependency execution layers, cycles are atomic. Vertices are ordered distinct string IDs. Edges (u,v) mean u must precede v. Both inputs may be single-pass iterators, edges may repeat. Reject unknown endpoints with ValueError.
def blocks(vertices, edges) returns a list of strongly connected components (lists), using sympy.utilities.iterables.strongly_connected_components. Sort within components and sort components by first input vertex position.
def layers(vertices, edges) returns a list of waves of components. Call blocks. A wave removes ALL currently predecessor-free components together. Order each wave by first vertex position. Empty graph gives [].""",
        """from solution import blocks,layers
assert blocks(['z','a','b'],[('a','z'),('z','a')])==[['z','a'],['b']]
assert layers(['z','a','b'],[('z','a')])==[[['z'],['b']],[['a']]]
""",
        """import random
from unittest.mock import patch
import solution
rng=random.Random(606)
for n in range(10):
 for rep in range(12):
  vs=rng.sample(list('qwertyuiop'),n)
  es=[(a,b) for a in vs for b in vs if rng.random()<.2]
  es+=es[:2]
  reach={v:{v} for v in vs}
  for a,b in es:reach[a].add(b)
  for v in vs:
   for w in vs:
    if v in reach[w]:reach[w]|=reach[v]
  parts=[]
  for a in vs:
   g=[b for b in vs if a in reach[b] and b in reach[a]]
   if a==g[0]:parts.append(g)
  assert blocks(iter(vs),iter(es))==parts
  todo=parts[:]; expected=[]
  while todo:
   ready=[g for g in todo if all(h==g or g[0] not in reach[h[0]] for h in todo)]
   assert ready
   expected.append(ready);todo=[g for g in todo if g not in ready]
  with patch.object(solution,'blocks',wraps=blocks) as spy:
   assert layers(iter(vs),iter(es))==expected
   if n>1: assert spy.called
for f in [blocks,layers]:
 try:f(iter(['a']),iter([('a','x')]))
 except ValueError:pass
 else:raise AssertionError
""",
    ),
    "gather": Case(
        "pandas",
        "swe",
        "pandas/core/indexers/chained_take.py",
        "pandas/core/indexers/utils.py",
        """Fuse two pandas positional takes with allow_fill=True. Inputs are 1D signed NumPy integer indexers with -1 meaning missing (never a Python negative index). Length n is nonnegative. Validate BOTH complete arrays even unused entries, using pandas.core.indexers.utils.validate_indices. Values below -1 raise ValueError, values >= source length raise IndexError.
def compose(first, second, n) returns a new np.intp indexer for taking first from length n then second from that result. Propagate missing values.
def gather(values, first, second, fill) calls compose and applies pandas.api.extensions.take once, preserving nullable pandas ExtensionArray dtype and filling missing positions with fill. Empty sources and repeated positions are valid.""",
        """from solution import compose,gather
import numpy as np
import pandas as pd
a=np.array([2,-1,0]);b=np.array([0,2,1,-1])
assert compose(a,b,3).tolist()==[2,0,-1,-1]
assert gather(pd.array([1,2,3],dtype="Int64"),a,b,99).tolist()==[3,1,99,99]
""",
        """from unittest.mock import patch
import solution
from pandas.api.extensions import take
rng=np.random.default_rng(413)
for n in range(6):
 for m in range(7):
  a=rng.integers(-1,n,size=m,dtype=np.int32); b=rng.integers(-1,m,size=7)
  x=a.copy();z=b.copy()
  r=compose(a,b,n)
  assert r.dtype==np.intp and r.tolist()==[int(a[i]) if i!=-1 else -1 for i in b]
  assert not np.shares_memory(a,r) and not np.shares_memory(b,r)
  for dtype,fill in [('Int64',-90),('string','missing')]:
   v=pd.array([str(i) if dtype=='string' else i for i in range(n)],dtype=dtype)
   ref=take(take(v,a,allow_fill=True,fill_value=fill),b,allow_fill=True,fill_value=fill)
   with patch.object(solution,'compose',wraps=compose) as spy:
    out=gather(v,a,b,fill)
    assert spy.called and ref.equals(out)
  assert np.array_equal(a,x) and np.array_equal(b,z)
for i,j,exc in [([5],[-1],IndexError),([-2],[-1],ValueError),([0],[1],IndexError),([],[0],IndexError),([0],[-2],ValueError)]:
 try:compose(np.array(i,dtype=int),np.array(j),2)
 except exc:pass
 else:raise AssertionError
""",
    ),
    "oof": Case(
        "sklearn",
        "ml",
        "sklearn/model_selection/group_oof.py",
        "sklearn/model_selection/_validation.py",
        """Implement leak-free multiclass out-of-fold predictions. Inputs X,y,groups are NumPy arrays. Labels are arbitrary integers. Some training folds lack classes. At least two groups. Estimator implements fit, classes_, predict_proba and supports sklearn.base.clone.
def aligned(estimator, X, classes) returns probabilities in the requested class order with zero columns for absent classes.
def out_of_fold(estimator, X, y, groups) uses sklearn.model_selection.LeaveOneGroupOut, fits a fresh clone per fold, calls aligned, returns a matrix in original row order and sorted global label order. Never fit the original estimator.""",
        """from solution import aligned,out_of_fold
from sklearn.dummy import DummyClassifier
import numpy as np
X=np.arange(12.).reshape(6,2); y=np.array([8,8,2,2,2,2]); g=np.array([1,1,2,2,3,3])
e=DummyClassifier(strategy='prior')
r=out_of_fold(e,X,y,g)
assert r.shape==(6,2) and np.allclose(r[:2],[[1,0],[1,0]]) and not hasattr(e,'classes_')
""",
        """from sklearn.datasets import load_wine
from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier
from unittest.mock import patch
import solution
for seed in [391,223,151,82]:
 X,y=load_wine(return_X_y=True)
 rng=np.random.default_rng(seed)
 y=np.array([51,-4,102])[y]
 g=rng.permutation(np.arange(len(y))%7)
 e=DecisionTreeClassifier(max_depth=3,random_state=5)
 original=(X.copy(),y.copy(),g.copy())
 with patch.object(solution,'aligned',wraps=aligned) as spy:
  r=out_of_fold(e,X,y,g)
  assert spy.called and not hasattr(e,'classes_')
 assert all(np.array_equal(a,b) for a,b in zip(original,(X,y,g)))
 for k in np.unique(g):
  m=g==k
  expected=clone(e).fit(X[~m],y[~m]).predict_proba(X[m])
  assert np.allclose(r[m],expected)
 assert (np.unique(y)[r.argmax(axis=1)]==y).mean()>.75
sub=clone(e).fit(X[y!=51],y[y!=51])
p=sub.predict_proba(X[:4])
assert np.allclose(aligned(sub,X[:4],np.array([102,12,-4])),np.column_stack([p[:,1],np.zeros(4),p[:,0]]))
""",
    ),
    "ranking": Case(
        "sklearn",
        "ml",
        "sklearn/metrics/group_ranking.py",
        "sklearn/metrics/_ranking.py",
        """Implement query-level weighted ranking metrics for binary classification, supporting ties without arbitrary tie breaking. Inputs are same-length 1D NumPy arrays, positive finite sample weights, finite scores, integer group IDs. Use sklearn.metrics.average_precision_score and roc_auc_score with sample weights.
def query_metrics(y, scores, weights) returns a tuple (weighted AP, weighted ROC AUC) or None if either class is absent.
def macro_metrics(y, scores, weights, groups) calls query_metrics for each group. Return (mean AP, mean AUC, valid group count). Average valid groups equally. Raise ValueError if none valid including empty input.""",
        """import numpy as np
from solution import query_metrics,macro_metrics
y=np.array([0,1,1,0]);s=np.array([.1,.9,.3,.4]);w=np.ones(4);g=np.array([1,1,2,2])
assert np.allclose(macro_metrics(y,s,w,g),(.75,.5,2))
assert query_metrics(y[:1],s[:1],w[:1]) is None
""",
        """from sklearn.datasets import load_breast_cancer
from sklearn.metrics import average_precision_score,roc_auc_score
from unittest.mock import patch
import solution
X,y=load_breast_cancer(return_X_y=True)
for seed in [119,200,78,144]:
 rng=np.random.default_rng(seed)
 s=X[:,rng.integers(10)].round(1);w=rng.lognormal(size=len(y))
 g=rng.integers(-20,75,size=len(y)); expected=[]
 original=[a.copy() for a in (y,s,w,g)]
 for k in np.unique(g):
  m=g==k
  if len(set(y[m]))>1: expected.append([f(y[m],s[m],sample_weight=w[m]) for f in (average_precision_score,roc_auc_score)])
 with patch.object(solution,'query_metrics',wraps=query_metrics) as spy:
  got=macro_metrics(y,s,w,g)
  assert spy.called and np.allclose(got,(*np.mean(expected,axis=0),len(expected)))
 assert all(np.array_equal(a,b) for a,b in zip(original,(y,s,w,g)))
for size in [0,5]:
 try:macro_metrics(*[np.ones(size)]*4)
 except ValueError:pass
 else:raise AssertionError
""",
    ),
    "erase": Case(
        "lean",
        "lean",
        "proof.txt",
        "src/Std/Data/HashMap/Lemmas.lean",
        """theorem projectGoal (m : Std.HashMap Nat Nat) (k q v : Nat) (h : k ≠ q) :
    ((m.erase k).insert k v)[q]? = m[q]? ∧
    ((m.erase k).insert k v).size = (m.erase k).size + 1 := by""",
        "",
        "",
    ),
    "window": Case(
        "lean",
        "lean",
        "proof.txt",
        "src/Init/Data/List/TakeDrop.lean",
        """theorem projectGoal (xs : List Nat) (i j : Nat) (h : i + j ≤ xs.length) :
    (xs.take i ++ (xs.drop i).take j) ++ xs.drop (i+j) = xs ∧
    ((xs.drop i).take j).length = j := by""",
        "",
        "",
    ),
}
