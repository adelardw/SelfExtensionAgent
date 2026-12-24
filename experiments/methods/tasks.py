"""From-scratch extension cases. Only the goal and public checks are visible."""

from experiments.adaptive_verification.tasks import vector
from experiments.field_trial.tasks import Case


def theorem(statement):
    return Case(
        "lean",
        "lean",
        "proof.txt",
        "src/Init/Data/List/Lemmas.lean",
        "theorem projectGoal " + statement + " := by",
        "",
        "",
    )


CASES = {
    "interval": vector(
        "pandas",
        "balanced_window",
        "returns [i,j] for a longest nonempty contiguous x[i:j] with equal numbers of strictly positive and strictly negative elements. Zeros count as neither. Prefer largest i among ties. Return [-1,-1] if absent. Expected linear time.",
        "assert balanced_window([2,0,-1,-1])==[0,3]",
        """import itertools
for n in range(1,8):
 for z in itertools.product([-2,0,3],repeat=n):
  a=list(z)
  ans=max(((j-i,i,[i,j]) for i in range(n) for j in range(i+1,n+1) if sum((v>0)-(v<0) for v in z[i:j])==0),default=(0,0,[-1,-1]))[-1]
  assert balanced_window(a)==ans and tuple(a)==z
assert balanced_window([1,-1]*26000)==[0,52000]
""",
    ),
    "rotation": vector(
        "sympy",
        "ring_start",
        "returns the largest zero-based starting index of a lexicographically least cyclic rotation. Handle repeated periods. Linear time and linear space or better.",
        "assert ring_start([3,1,2])==1",
        """import itertools
for n in range(1,9):
 for z in itertools.product([-4,0,2],repeat=n):
  a=list(z)
  assert ring_start(a)==-min((z[i:]+z[:i],-i) for i in range(n))[1]
  assert tuple(a)==z
assert ring_start([4,1]*14000)==27999
""",
    ),
    "horizon": vector(
        "pandas",
        "higher_span",
        "returns a list. For each index i return how many consecutive preceding elements in circular order are <= x[i] before the first strictly greater element, excluding i, at most len(x)-1. Linear time.",
        "assert higher_span([2,4,1])==[1,2,0]",
        """import itertools
for n in range(1,8):
 for z in itertools.product([-2,0,2],repeat=n):
  a=list(z)
  expected=[next((j-1 for j in range(1,n) if z[(i-j)%n]>z[i]),n-1) for i in range(n)]
  assert higher_span(a)==expected and tuple(a)==z
assert higher_span([1]*26000)==[25999]*26000
""",
    ),
    "jackknife": vector(
        "sklearn",
        "excluded_mean",
        "returns a float NumPy vector. Entry i is the mean of all elements except i. Return 0 for singleton. Avoid catastrophic cancellation even when one observation dominates. Linear time.",
        "np.testing.assert_allclose(excluded_mean(np.array([1.,2.,6.])), [4.,3.5,1.5])",
        """import math
for x in [[1.],[2,2,-3,3],[1e22,-1e22,2.,4.], [1e30,1.,1.,1.],[-3,1e16,5.], [0.,1e-200,1e-202]]:
 a=np.array(x,dtype=float)
 y=excluded_mean(a)
 assert isinstance(y,np.ndarray) and y.dtype.kind=='f'
 np.testing.assert_allclose(y,[math.fsum(x[:i]+x[i+1:])/max(1,len(x)-1) for i in range(len(x))],rtol=1e-9,atol=0.)
 np.testing.assert_array_equal(a,x)
np.testing.assert_allclose(excluded_mean(np.ones(20000)),1.)
""",
    ),
    "prox": vector(
        "sklearn",
        "simplex_project",
        "returns the Euclidean nearest vector to x with nonnegative entries summing to one. Float NumPy output, O(n log n) time. Preserve accuracy under large constant offsets.",
        "np.testing.assert_allclose(simplex_project(np.array([1.,1.,0.])),[0.5,0.5,0.])",
        """import itertools
for z in [*itertools.product([-3.,0.,.125,1.],repeat=4),[1.],[1e18]*3,[-1e20]*5,[-1.e9,0.,0.,0.]]:
 a=np.array(z)
 y=simplex_project(a)
 assert isinstance(y,np.ndarray) and y.dtype.kind=='f' and y.shape==a.shape
 assert np.min(y)>=-1e-11 and abs(y.sum()-1)<1e-10
 d=a-a.max()-y
 assert np.max(d)-np.dot(d,y)<1e-9
 np.testing.assert_array_equal(a,z)
""",
    ),
    "ranking": vector(
        "sklearn",
        "past_rank",
        "returns a float NumPy vector of sequential mid-percentiles. For each i compare x[i] against strictly earlier observations only. Return (number smaller + half the number equal)/i for i>0 and 0.5 for i=0. O(n log n) time and O(n) space.",
        "np.testing.assert_allclose(past_rank(np.array([2.,1.,3.])),[.5,0.,1.])",
        """rng=np.random.default_rng(42)
for a in [np.array([3.]),np.zeros(13),rng.normal(size=50),rng.integers(-5,5,size=500).astype(float)]:
 b=a.copy()
 y=past_rank(a)
 assert isinstance(y,np.ndarray) and y.dtype.kind=='f'
 np.testing.assert_allclose(y,[.5]+[np.mean((b[:i]<v)+.5*(b[:i]==v)) for i,v in enumerate(b) if i])
 np.testing.assert_array_equal(a,b)
np.testing.assert_allclose(past_rank(np.arange(30000.)),[.5]+[1.]*29999)
""",
    ),
    "reserve": theorem(
        "(n p q r : Nat) (h : 3*p + 2*q + r ≤ n) (k : 2*r ≤ q) :\n  n - (p + q) ≥ 2*p + 3*r ∧ p + r ≤ n"
    ),
    "mapping": theorem(
        "(f g : Nat → Nat) (xs ys : List Nat) :\n  (((xs ++ ys).reverse.map f).map g).reverse = xs.map (g ∘ f) ++ ys.map (g ∘ f)"
    ),
    "chain": theorem(
        "(xs : List Nat) (p : Nat → Bool) :\n  (xs.filter p).length + (xs.filter (fun a => !(p a))).length = xs.length"
    ),
}
