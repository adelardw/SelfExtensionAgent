"""Fresh release extensions. Only Case.goal() and public.py are model-visible."""

from experiments.field_trial.tasks import Case

CASES = {
    "multidiff": Case(
        "pandas",
        "swe",
        "pandas/core/bag_diff.py",
        "pandas/core/algorithms.py",
        """Compare two event logs, respecting multiplicities. Keys are arbitrary hashable objects, including None and tuples.
def unmatched(left,right) takes two single-pass iterators of keys. Match the first occurrence of a key on the left with its first on the right, etc. Return a tuple (unmatched_left_positions, unmatched_right_positions) of lists of zero-based positions in ascending order. Expected O(n+m) time.""",
        """from solution import unmatched
assert unmatched([4,3,4,4],[4,2,4])==([1,3],[1])
""",
        """import random
rng=random.Random(441)
for i in range(90):
 a,b=([rng.choice([None,1,7,('k',),False,'v',1]) for _ in range(rng.randrange(i+1))] for j in range(2))
 def diff(x,y):return [k for k,t in enumerate(x) if x[:k+1].count(t)>y.count(t)]
 assert unmatched(iter(a),iter(b))==(diff(a,b),diff(b,a))
""",
    ),
    "interval_union": Case(
        "sympy",
        "swe",
        "sympy/utilities/depth_segments.py",
        "sympy/utilities/iterables.py",
        """Find regions of high coverage.
def segments(pairs,k) returns a list of maximal nonempty half-open (lo,hi) integer intervals where the count of covering input intervals is at least k. Merge touching output intervals and order by lo. pairs is a single-pass iterator of (a,b), a<=b, each denoting [a,b). Multiplicity counts. k is a positive integer. Work in O(n log n), independent of coordinate size.""",
        """from solution import segments
assert segments([(1,4),(2,5),(5,7),(3,6)],2)==[(2,6)]
""",
        """import random
r=random.Random(773)
for n in range(40):
 a=[tuple(sorted(r.choices(range(-7,9),k=2))) for _ in range(n)]
 for k in (1,2,3,n+1):
  covered={j for j in range(-7,9) if sum(x<=j<y for x,y in a)>=k}
  starts=sorted(j for j in covered if j-1 not in covered)
  stops=sorted(j+1 for j in covered if j+1 not in covered)
  assert segments(iter(a),k)==list(zip(starts,stops))
v=10**30
assert segments(iter([(v,v+2),(-v,v),(v+1,v+1)]),1)==[(-v,v+2)]
""",
    ),
    "window": Case(
        "pandas",
        "swe",
        "pandas/core/trailing_peaks.py",
        "pandas/core/algorithms.py",
        """Process unbounded numeric telemetry.
def peaks(xs,k) yields the absolute zero-based position of the most recent maximum of the last k values at each input step, including the initial shorter windows. xs is a single-pass iterator of integers. Positive integer k. Linear time, O(k) space, no lookahead.""",
        """from solution import peaks
assert list(peaks([1,4,4,1,0],2))==[0,1,2,2,3]
""",
        """import random
r=random.Random(984)
for n in range(50):
 a=r.choices(range(-3,4),k=n)
 for k in [1,2,8,90]:
  assert list(peaks(iter(a),k))==[max(range(max(i-k+1,0),i+1),key=lambda j:(a[j],j)) for i in range(n)]
def limited():
 yield 4
 raise ValueError('read ahead')
assert next(iter(peaks(limited(),3)))==0
""",
    ),
    "midrank": Case(
        "sklearn",
        "ml",
        "sklearn/metrics/empirical_cdf.py",
        "sklearn/metrics/_ranking.py",
        """Compute a percentile feature for tied observations.
def percentiles(x) returns a 1D NumPy float array. For each value v in a nonempty finite real vector x, return (number strictly smaller + half the number equal) / len(x), in original order. O(n log n).
percentiles(x) is permutation equivariant for all nonempty real vectors.
percentiles(x) is translation invariant for all nonempty real vectors.""",
        """from solution import percentiles
import numpy as np
np.testing.assert_allclose(percentiles(np.array([4.,1.,3.,5.])),[.625,.125,.375,.875])
""",
        """r=np.random.default_rng(16)
for n in range(1,38):
 for x in (r.integers(-2,3,n),r.normal(size=n)[::-1]):
  got=percentiles(x)
  assert got.shape==x.shape and got.dtype.kind=='f'
  np.testing.assert_allclose(got,[np.mean(x<v)+.5*np.mean(x==v) for v in x])
""",
    ),
    "weighted_rows": Case(
        "sklearn",
        "ml",
        "sklearn/preprocessing/row_stats.py",
        "sklearn/preprocessing/_target_encoder.py",
        """Compute weighted features with missing data.
def stats(x,w) accepts a 2D real NumPy matrix and nonnegative finite NumPy weights w broadcastable to x. Return a float array of shape (n_rows,2) with weighted mean and weighted population variance for each row, ignoring nonfinite x. Both zero for zero total valid weight. Keep accuracy with large offsets.""",
        """from solution import stats
import numpy as np
np.testing.assert_allclose(stats(np.array([[0.,2.],[1.,5.]]),np.array([1.,3.])),[[1.5,.75],[4.,3.]])
""",
        """r=np.random.default_rng(82)
for n,m in ((0,3),(3,0),(6,2),(4,7)):
 for shape in [(),(m,),(n,1),(n,m)]:
  x=r.normal(size=(n,m))
  x[::2,::2]=np.nan
  x[1::3,1::2]=np.inf
  w=r.integers(0,4,shape).astype(float)
  ref=np.zeros((n,2))
  for i,(a,b) in enumerate(zip(x,np.broadcast_to(w,x.shape))):
   ok=np.isfinite(a)&(b>0)
   if ok.any():
    v=a[ok];t=b[ok];u=np.average(v,weights=t)
    ref[i]=(u,np.average((v-u)**2,weights=t))
  got=stats(x,w)
  assert got.shape==ref.shape
  np.testing.assert_allclose(got,ref,atol=1e-8)
np.testing.assert_allclose(stats(np.array([[1e10-1,1e10+1]]),np.array(1.)),[[1e10,1.]])
""",
    ),
    "projection": Case(
        "sklearn",
        "ml",
        "sklearn/metrics/probability_projection.py",
        "sklearn/metrics/pairwise.py",
        """Project unconstrained scores onto probabilities.
def project(x) returns the nearest vector in Euclidean distance with nonnegative entries summing to one, as a 1D NumPy float array in input order. x is a nonempty real vector with finite entries in [-1e8,1e8]. Absolute accuracy 1e-6.
project(x) is permutation equivariant for all nonempty real vectors.
project(x) is translation invariant for all nonempty real vectors.""",
        """from solution import project
import numpy as np
np.testing.assert_allclose(project(np.array([1.,0.,0.])),[1.,0.,0.])
np.testing.assert_allclose(project(np.array([1.,1.])),[.5,.5])
""",
        """r=np.random.default_rng(902)
for n in range(1,25):
 for x in [r.normal(size=n),r.uniform(-.1,.1,n)+1e7,-np.arange(n)]:
  y=project(x)
  assert y.shape==x.shape and y.dtype.kind=='f'
  assert min(y)>=-1e-6 and abs(sum(y)-1)<1e-6
  tau=(x-y)[np.argmax(y)]
  np.testing.assert_allclose(y,np.maximum(x-tau,0),atol=1e-6,rtol=0)
""",
    ),
    "map_parts": Case(
        "lean",
        "lean",
        "MapParts.txt",
        "src/Init/Data/List/TakeDrop.lean",
        """theorem projectGoal (xs : List Nat) (f : Nat → Nat) (n : Nat) :
    (xs.take n).map f ++ (xs.drop n).map f = xs.map f := by""",
        "",
        "",
    ),
    "reverse_cat": Case(
        "lean",
        "lean",
        "ReverseCat.txt",
        "src/Init/Data/List/Lemmas.lean",
        """theorem projectGoal (xs ys : List Nat) :
    (ys.reverse ++ xs.reverse).reverse = xs ++ ys := by""",
        "",
        "",
    ),
    "double_filter": Case(
        "lean",
        "lean",
        "DoubleFilter.txt",
        "src/Init/Data/List/Lemmas.lean",
        """theorem projectGoal (xs : List Nat) (p : Nat → Bool) :
    (xs.filter p).filter p = xs.filter p := by""",
        "",
        "",
    ),
}
