"""New tasks for the frozen worker catalogue. No IDs are sent to the model."""

from .tasks import theorem, vector

CASES = {
    "span": vector(
        "pandas",
        "closest_left",
        "returns a list of zero-based indices. Entry i is the nearest j<i with x[j] strictly smaller than x[i]. Use -1 when absent. Linear time.",
        "assert closest_left([3,5,4])==[-1,0,0]",
        """import itertools
for k in range(1,8):
 for z in itertools.product([-3,0,2],repeat=k):
  a=list(z)
  assert closest_left(a)==[max((j for j in range(i) if z[j]<v),default=-1) for i,v in enumerate(z)]
  assert tuple(a)==z
assert closest_left([2]*50000)==[-1]*50000
""",
    ),
    "schedule": vector(
        "sympy",
        "peak_segment",
        "returns the largest possible sum of a nonempty contiguous segment with no repeated value. Values can be negative. Expected linear time.",
        "assert peak_segment([3,5,3,2])==10",
        """import itertools
for k in range(1,7):
 for z in itertools.product([-5,-1,0,4],repeat=k):
  a=list(z)
  want=max(sum(z[i:j]) for i in range(k) for j in range(i+1,k+1) if len(set(z[i:j]))==j-i)
  assert peak_segment(a)==want and tuple(a)==z
assert peak_segment(list(range(30000)))==449985000
""",
    ),
    "count": vector(
        "pandas",
        "subarray_divisible",
        "returns the number of nonempty contiguous slices whose sum is divisible by len(x). Expected linear time.",
        "assert subarray_divisible([1,2,3])==3",
        """import itertools
for k in range(1,8):
 for z in itertools.product([-3,0,4],repeat=k):
  a=list(z)
  assert subarray_divisible(a)==sum(sum(z[i:j])%k==0 for i in range(k) for j in range(i+1,k+1))
  assert tuple(a)==z
assert subarray_divisible([0]*70000)==2450035000
""",
    ),
    "density": vector(
        "sklearn",
        "log_probabilities",
        "returns the log of the softmax probabilities in a float NumPy vector. Avoid overflow or loss of accuracy for logits differing by thousands and large shared offsets. Linear time.",
        "np.testing.assert_allclose(log_probabilities(np.array([2.,2.])),[-np.log(2.),-np.log(2.)])",
        """import math
for z in [[-5000,0,5000],[1e20]*5,[-1e20]*4,[0.],[-5,7,8,7],[1e12,1e12+2,1e12+1]]:
 a=np.array(z,dtype=float)
 y=log_probabilities(a)
 assert isinstance(y,np.ndarray) and y.dtype.kind=='f'
 b=np.array(z,dtype=float)-max(z)
 np.testing.assert_allclose(y,b-math.log(math.fsum(map(math.exp,b))),rtol=1e-10,atol=1e-11)
 np.testing.assert_array_equal(a,z)
""",
    ),
    "shrink": vector(
        "sklearn",
        "isotonic_fit",
        "returns a float NumPy vector y minimizing sum((x-y)**2) subject to y[i]<=y[i+1]. Unit weights. Linear time and space.",
        "np.testing.assert_allclose(isotonic_fit(np.array([2.,0.,4.])),[1.,1.,4.])",
        """import itertools
for z in [*itertools.product([-3.,1.,6.],repeat=5),[1.],list(range(20000,0,-1))]:
 a=np.array(z,dtype=float)
 y=isotonic_fit(a)
 assert isinstance(y,np.ndarray) and y.dtype.kind=='f' and a.shape==y.shape
 assert np.all(np.diff(y)>=-1e-10)
 residual=(np.array(z)-y).cumsum()
 assert abs(residual[-1])<1e-7 and np.all(residual>=-1e-7)
 assert np.all(np.abs(residual[:-1]*np.diff(y))<1e-7)
 np.testing.assert_array_equal(a,z)
""",
    ),
    "entropy": vector(
        "sklearn",
        "empirical_entropy",
        "returns the Shannon entropy in natural units of the empirical distribution of distinct values. Treat equal signed zeros as the same value. Return a scalar. O(n log n) or better.",
        "np.testing.assert_allclose(empirical_entropy(np.array([4.,9.])),np.log(2.))",
        """import collections,math
for z in [[3.],[0.,0.,-0.,1.],[2.,-3.,2.,-3.,1.],[7.]*1000+[1.],list(range(20000))]:
 a=np.array(z,dtype=float)
 y=empirical_entropy(a)
 assert np.isscalar(y)
 np.testing.assert_allclose(y,math.fsum((v/len(z))*math.log(len(z)/v) for v in collections.Counter(z).values()),rtol=1e-9,atol=1e-12)
 np.testing.assert_array_equal(a,z)
""",
    ),
    "offset": theorem(
        "(n m k : Nat) (h : n ≤ m) (t : m < k + n) :\n  ∃ d : Nat, m = n + d ∧ d < k"
    ),
    "distrib": theorem("(p q r : Prop) : (p ∧ (q ∨ r)) ↔ ((p ∧ q) ∨ (p ∧ r))"),
    "filter": theorem(
        "(xs ys : List Nat) (p : Nat → Bool) :\n  ((xs ++ ys).filter p).reverse = ys.reverse.filter p ++ xs.reverse.filter p"
    ),
}
