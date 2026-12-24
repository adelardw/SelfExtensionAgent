"""Fresh extensions. Controls and hidden oracles never enter the agent checkout."""

from experiments.field_trial.tasks import Case

CASES = {
    "runs": Case(
        "pandas",
        "swe",
        "pandas/core/run_offsets.py",
        "pandas/core/algorithms.py",
        """Build a streaming run index for arbitrary equality-comparable records, including unhashable lists and None. Inputs can be single-pass.
def runs(xs) yields (value, start, stop) for consecutive equal records with zero-based half-open offsets. No materialization. At most one element of lookahead.
def stitch(chunks) receives a stream of streams and yields the same triples for their concatenation, coalescing runs through empty chunks. Use runs. Both functions need constant auxiliary space and must work on unbounded streams with finite runs.""",
        """from solution import runs,stitch
assert list(runs([1,1,3]))==[(1,0,2),(3,2,3)]
assert list(stitch([[1],[],[1,2]]))==[(1,0,2),(2,2,3)]
""",
        """import random
rng=random.Random(310)
for i in range(50):
 cs=[[rng.choice([None,[],[1]]) for _ in range(rng.randrange(6))] for j in range(i)]
 flat=sum(cs,[])
 starts=[j for j,x in enumerate(flat) if not j or x!=flat[j-1]]
 expected=[(flat[k],k,t) for k,t in zip(starts,starts[1:]+[len(flat)])]
 assert list(runs(iter(flat)))==expected
 assert list(stitch(map(iter,cs)))==expected
def bounded():
 yield 4
 yield 4
 yield 8
 raise AssertionError("excess lookahead")
assert next(iter(runs(bounded())))==(4,0,2)
assert next(iter(stitch([bounded()])))==(4,0,2)
""",
    ),
    "closure": Case(
        "sympy",
        "swe",
        "sympy/utilities/dependency_order.py",
        "sympy/utilities/iterables.py",
        """Build a stable dependency planner. All inputs may be single-pass and keys are hashable but not necessarily orderable.
def order(nodes, edges, targets) returns a list of exactly the targets and their transitive prerequisites. Edge (u,v) means u is needed by v. Nodes lists all keys once. At every step choose the earliest currently available needed key in nodes order. Ignore cycles outside the closure. Raise ValueError on a cycle inside it. Support duplicate edges and deep graphs without recursion. Input keys are valid. O((V+E) log V) or better.""",
        """from solution import order
assert order('abcde',[('c','a'),('a','d'),('b','d')],['d'])==list('bcad')
assert order('abc',[('a','a')],['c'])==['c']
""",
        """import random
rng=random.Random(951)
for n in range(1,36):
 keys=list(range(n)); rng.shuffle(keys)
 e=[(i,j) for i in range(n) for j in range(i+1,n) if rng.random()<.22]
 need={n-1}
 for u,v in reversed(e):
  if v in need:need.add(u)
 expected=[]
 while need:
  k=next(x for x in keys if x in need and all(u not in need for u,v in e if v==x))
  need.remove(k);expected.append(k)
 assert order(iter(keys),iter(e+e),iter([n-1]))==expected
assert order(range(2500),((i,i+1) for i in range(2499)),[2499])==list(range(2500))
try: order('ab',[('a','b'),('b','a')],['a'])
except ValueError:pass
else:raise AssertionError
""",
    ),
    "join": Case(
        "pandas",
        "swe",
        "pandas/core/temporal_match.py",
        "pandas/core/algorithms.py",
        """Implement a grouped, backward nearest-time join.
def indexer(left,right,tolerance=None) takes two unsorted single-pass iterables of (key,time) pairs. Keys are hashable and not necessarily comparable, times arbitrary precision integers. Return a list of right positions in left input order. For each row pick the same key with greatest time <= left time, breaking ties by LAST original right position. Missing gives -1. If tolerance is provided accept gaps at most that nonnegative integer. O((L+R) log(R+2)) time.""",
        """from solution import indexer
assert indexer([('a',5),('b',2),('a',0)],[('a',3),('a',3),('a',10)])==[1,-1,-1]
assert indexer([(None,4)],[(None,2)],1)==[-1]
""",
        """import random
r=random.Random(715)
for i in range(70):
 mk=lambda n:[(r.choice([1,'x',None]),r.randrange(-5,5)+2**65) for _ in range(n)]
 a,b=mk(19),mk(i)
 for t in (None,0,2):
  expected=[max(((s,j) for j,(k,s) in enumerate(b) if x==k and s<=y and (t is None or y-s<=t)),default=(0,-1))[1] for x,y in a]
  assert indexer(iter(a),iter(b),t)==expected
""",
    ),
    "ranking": Case(
        "sklearn",
        "ml",
        "sklearn/metrics/weighted_order.py",
        "sklearn/metrics/_ranking.py",
        """Implement weighted binary ranking.
def concordance(y, score, w) takes equal-length one-dimensional NumPy arrays of binary labels 0/1, finite scores and nonnegative floating weights. Return the weighted fraction of positive-negative pairs where the positive ranks higher, awarding half credit for equal scores. Pair weight is the product of sample weights. Raise ValueError when either class has zero total weight. Must be O(n log n) or faster and use O(n) space.""",
        """import numpy as np
from solution import concordance
assert np.isclose(concordance(np.array([1,0,0]),np.array([2.,2.,1.]),np.array([1.,2.,1.])),2/3)
""",
        """r=np.random.default_rng(591)
for n in range(45):
 y=r.integers(2,size=n); s=r.integers(-2,3,size=n); w=r.integers(4,size=n)*.125
 i,j=np.where((y[:,None]==1)&(y[None,:]==0))
 weight=w[i]*w[j]
 if not weight.sum():
  try:concordance(y,s,w)
  except ValueError:continue
  raise AssertionError
 value=((s[i]>s[j])+.5*(s[i]==s[j]))@weight/weight.sum()
 assert np.isclose(concordance(y,s,w),value)
""",
    ),
    "smoothing": Case(
        "sklearn",
        "ml",
        "sklearn/preprocessing/loo_stats.py",
        "sklearn/preprocessing/_target_encoder.py",
        """Build a leakage-free leave-one-out target encoder.
def encode(keys, y, alpha) takes a list of arbitrary hashable categories (possibly mixed types and None), a finite real NumPy vector, and scalar alpha >= 0. Return a float array in input order. For row i compute (sum_other_in_category + alpha * global_mean_excluding_i) / (count_other_in_category + alpha). On zero denominator use global_mean_excluding_i. For one row return [nan], for empty input return an empty array. Need O(n) expected time.""",
        """from solution import encode
import numpy as np
np.testing.assert_allclose(encode(['a','a','b'],np.array([0.,2.,4.]),1.),[2.5,1.,1.])
""",
        """import random
rng=random.Random(518)
for n in range(32):
 x=[rng.choice([1,None,'x',(1,2)]) for _ in range(n)]
 y=np.array([rng.randrange(-5,6) for _ in range(n)])
 for a in (0.,.3,1e4):
  expected=[]
  for i,key in enumerate(x):
   g=np.delete(y,i).mean() if n>1 else np.nan
   same=[v for j,v in enumerate(y) if i!=j and x[j]==key]
   expected.append((sum(same)+a*g)/(len(same)+a) if same else g)
  got=encode(x,y,a)
  assert isinstance(got,np.ndarray) and got.dtype.kind=='f'
  np.testing.assert_allclose(got,expected,atol=1e-10,equal_nan=True)
""",
    ),
    "softmax": Case(
        "sklearn",
        "ml",
        "sklearn/metrics/masked_probabilities.py",
        "sklearn/metrics/pairwise.py",
        """Build stable masked probabilities.
def probabilities(x, mask) accepts a 2D real NumPy matrix and a boolean mask broadcastable to x. Return a floating array of the same shape. Only True entries participate. Ignore NaNs and negative infinity. If any participating entries are positive infinity, distribute unit mass uniformly among those entries only. Otherwise apply numerically stable row-wise softmax on finite participating entries. Other outputs are zero, including rows with no eligible entries. Support empty dimensions. Do not change global NumPy error settings.""",
        """import numpy as np
from solution import probabilities
np.testing.assert_allclose(probabilities(np.array([[1000,1000,0],[1,1,9]]),np.array([True,True,False])),[[.5,.5,0],[.5,.5,0]])
""",
        """rng=np.random.default_rng(917)
for n,m in ((0,3),(4,0),(7,1),(24,8)):
 for shape in [(m,),(n,1),(n,m)]:
  x=rng.choice([np.nan,np.inf,-np.inf,0.,-1000.,5.,4.],size=(n,m))
  mask=rng.random(shape)>.3
  expected=np.zeros_like(x)
  for i,(v,k) in enumerate(zip(x,np.broadcast_to(mask,x.shape))):
   pos=k&np.isposinf(v); f=k&np.isfinite(v)
   if pos.any():expected[i,pos]=1/pos.sum()
   elif f.any():
    z=np.exp(v[f]-max(v[f]));expected[i,f]=z/z.sum()
  saved=x.copy()
  got=probabilities(x,mask)
  np.testing.assert_allclose(got,expected,atol=1e-12)
  np.testing.assert_equal(saved,x)
""",
    ),
    "reverse_partition": Case(
        "lean",
        "lean",
        "ReversePartition.txt",
        "src/Init/Data/List/TakeDrop.lean",
        """theorem projectGoal (xs : List Nat) (k : Nat) :
    (xs.drop k).reverse ++ (xs.take k).reverse = xs.reverse := by""",
        "",
        "",
    ),
    "selection": Case(
        "lean",
        "lean",
        "Selection.txt",
        "src/Init/Data/List/Lemmas.lean",
        """theorem projectGoal (xs : List Nat) (p : Nat → Bool) :
    (xs.filter p).length + (xs.filter (fun x => !(p x))).length = xs.length := by""",
        "",
        "",
    ),
    "tails": Case(
        "lean",
        "lean",
        "Tails.txt",
        "src/Init/Data/List/Nat/TakeDrop.lean",
        """theorem projectGoal (xs ys : List Nat) (n : Nat) (h : xs.length ≤ n) :
    (xs ++ ys).drop n = ys.drop (n - xs.length) := by""",
        "",
        "",
    ),
}
