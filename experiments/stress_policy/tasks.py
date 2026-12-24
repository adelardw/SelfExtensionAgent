"""New from-scratch extensions. No hidden predicates are included in goal()."""

from experiments.field_trial.tasks import Case
from experiments.methods.tasks import theorem, vector

CASES = {
    "draw": vector(
        "pandas",
        "best_drawdown",
        "returns [i,j] maximizing x[i]-x[j] over i<j, with strictly positive drop. Prefer smallest duration j-i, then earliest i. Return [-1,-1] if no drop. Linear time.",
        "assert best_drawdown([1,5,4,0])==[1,3]",
        """import itertools
for n in range(1,8):
 for z in itertools.product([-2,0,3],repeat=n):
  a=list(z)
  ans=min(((i,j) for i in range(n) for j in range(i+1,n) if z[i]>z[j]),key=lambda p:(z[p[1]]-z[p[0]],p[1]-p[0],p[0]),default=(-1,-1))
  assert best_drawdown(a)==list(ans) and a==list(z)
assert best_drawdown([10**40,10**40-1])==[0,1]
assert best_drawdown(list(range(30000)))==[-1,-1]
""",
    ),
    "ramp": vector(
        "sympy",
        "maximum_ramp",
        "returns the greatest distance j-i for 0 <= i <= j < len(x) such that x[i] <= x[j]. Linear time.",
        "assert maximum_ramp([7,3,9,4,5])==3",
        """import itertools
for n in range(1,8):
 for z in itertools.product([-5,0,7],repeat=n):
  x=list(z)
  assert maximum_ramp(x)==max(j-i for i in range(n) for j in range(i,n) if x[i]<=x[j]) and x==list(z)
assert maximum_ramp(list(range(30000,0,-1)))==0
""",
    ),
    "quotas": vector(
        "pandas",
        "near_repeats",
        "returns the number of nonempty contiguous subarrays having exactly two distinct values. Count equal slices at different positions separately. Expected linear time.",
        "assert near_repeats([1,2,1])==3",
        """import itertools
for n in range(1,8):
 for z in itertools.product([-2,0,4],repeat=n):
  a=list(z)
  assert near_repeats(a)==sum(len(set(z[i:j]))==2 for j in range(1,n+1) for i in range(j)) and a==list(z)
assert near_repeats([0,1]*13000)==26000*25999//2
""",
    ),
    "join": Case(
        "sympy",
        "swe",
        "sympy/utilities/merge_batches.py",
        "sympy/utilities/iterables.py",
        """Both inputs are single-pass sorted streams of integers, possibly infinite. Each equal-value run is finite. Use constant extra storage.
def pack(stream) yields (value, multiplicity) for each run. Consume at most one element beyond a run before emitting it.
def intersect(left, right) yields the sorted multiset intersection as individual integers. Use pack on each stream and merge lazily.""",
        """from solution import pack,intersect
assert list(pack([2,2,7]))==[(2,2),(7,1)]
assert list(intersect([1,2],[2,4]))==[2]
""",
        """import itertools,random,collections
from unittest.mock import patch
import solution
rng=random.Random(6108)
for _ in range(150):
 a,b=[sorted(rng.choices(range(-5,5),k=rng.randrange(26))) for _ in range(2)]
 assert list(pack(iter(a)))==sorted(collections.Counter(a).items())
 assert list(intersect(iter(a),iter(b)))==sorted((collections.Counter(a)&collections.Counter(b)).elements())
with patch.object(solution,'pack',wraps=pack) as spy:
 assert list(intersect(iter([1,2]),iter([2,2])))==[2]
 assert spy.call_count==2
def bounded(step=1):
 yield from range(0,100*step,step)
 raise AssertionError('read too far')
s=bounded()
assert next(iter(pack(s)))==(0,1) and next(s)==2
assert list(itertools.islice(intersect(bounded(),bounded(3)),20))==list(range(0,60,3))
""",
    ),
    "margin": vector(
        "sklearn",
        "margin_cost",
        "returns a float NumPy vector containing the binary logistic loss log(1+exp(-t)) for each signed margin t in x. Keep relative accuracy including tails and extreme inputs.",
        "assert np.allclose(margin_cost(np.array([0.])),[np.log(2)])",
        """rng=np.random.default_rng(998)
for z in [rng.normal(size=57),np.linspace(-600,600,101),np.array([1.e250,-1.e250,38.,-38.]),np.array([1.e-8])]:
 x=z.copy()
 p=margin_cost(x)
 assert np.array_equal(x,z) and isinstance(p,np.ndarray) and p.shape==x.shape
 np.testing.assert_allclose(p,np.logaddexp(0.,-z),rtol=1.e-8,atol=0.)
""",
    ),
    "directions": vector(
        "sklearn",
        "unit_direction",
        "returns a float NumPy vector with Euclidean norm one pointing in the direction of x. For an all-zero vector return zeros of the same shape. Handle very large and very small magnitudes.",
        "assert np.allclose(unit_direction(np.array([3.,4.])),[.6,.8])",
        """import math
rng=np.random.default_rng(5782)
for z in [rng.normal(size=113),np.zeros(1),np.array([-2.]),np.array([1e-260,2e-260]),np.array([-4e210,1e210,0.]),np.zeros(21)]:
 x=z.copy()
 p=unit_direction(x)
 assert np.array_equal(x,z) and isinstance(p,np.ndarray) and p.shape==x.shape
 np.testing.assert_allclose(p,z/(math.hypot(*z) or 1),rtol=1.e-8,atol=1.e-12)
""",
    ),
    "monotone": vector(
        "sklearn",
        "fit_isotonic",
        "returns the least-squares nondecreasing fit of the sequence x in its original order, as a float NumPy vector. All observations have unit weight. Linear time.",
        "assert np.allclose(fit_isotonic(np.array([3.,1.,4.])),[2.,2.,4.])",
        """import itertools
for n in range(1,7):
 for z in itertools.product([-2.,0.,3.],repeat=n):
  x=np.array(z)
  p=fit_isotonic(x)
  ref=[max(min(sum(z[k:j])/(j-k) for j in range(i+1,n+1)) for k in range(i+1)) for i in range(n)]
  assert np.array_equal(x,z) and isinstance(p,np.ndarray) and p.shape==x.shape
  np.testing.assert_allclose(p,ref,rtol=1e-8,atol=1e-10)
np.testing.assert_allclose(fit_isotonic(np.arange(12000.)[::-1]),5999.5)
""",
    ),
    "abstain": Case(
        "sklearn",
        "ml",
        "sklearn/metrics/selective_score.py",
        "sklearn/metrics/_ranking.py",
        """Inputs are equal-length one-dimensional NumPy arrays. correct is boolean, confidence contains finite real scores. Include a whole tie group at a time in decreasing confidence order. No input mutation. O(n log n) time.
def curve(correct, confidence) returns a list of (coverage, risk) pairs for each nonempty prefix ending at a tie group boundary. Coverage is the fraction selected and risk the fraction incorrect among the selected. Empty input gives [].
def area(correct, confidence) returns the sum over curve points of risk times the increase in coverage (initial coverage zero). Call curve. Empty input gives 0.0.""",
        """from solution import curve,area
import numpy as np
x=np.array([True,False])
s=np.array([2.,1.])
assert np.allclose(curve(x,s),[(.5,0.),(1.,.5)])
assert np.isclose(area(x,s),.25)
""",
        """from unittest.mock import patch
import solution
rng=np.random.default_rng(942)
for n in [0,1,2,5,32,55]:
 for _ in range(10):
  x=rng.random(n)>.4
  y=rng.integers(-2,3,n).astype(float)
  a,b=x.copy(),y.copy()
  expected=[(np.mean(y>=v),1-x[y>=v].mean()) for v in sorted(set(y),reverse=True)]
  out=curve(x,y)
  assert isinstance(out,list) and len(out)==len(expected) and all(type(t)==tuple for t in out)
  np.testing.assert_allclose(out,expected,atol=1.e-12)
  with patch.object(solution,'curve',wraps=curve) as spy:
   assert abs(area(x,y)-sum((q-(expected[i-1][0] if i else 0))*r for i,(q,r) in enumerate(expected)))<1.e-9
   assert not n or spy.called
  assert np.array_equal(a,x) and np.array_equal(b,y)
""",
    ),
    "countdown": theorem("(n : Nat) : n ≤ 2 ^ n"),
    "lists": theorem(
        "(xs : List Nat) (f : Nat → Nat) : (xs.map f).sum = (xs.reverse.map f).sum"
    ),
    "ceiling": theorem("(a b : Nat) (h : 5*a + 4 ≤ 2*b) : a + 1 ≤ b / 2"),
    "filtering": theorem(
        "(xs : List Nat) (p : Nat → Bool) : (xs.filter p).length + (xs.filter (fun x => !(p x))).length = xs.length"
    ),
}
