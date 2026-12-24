"""One-file extension problems. No per-task solver or privileged tool is supplied."""

from experiments.methods.tasks import vector, theorem

CASES = {
    "peaks": vector(
        "pandas",
        "record_gaps",
        "returns, for every position i, the distance to the next strictly larger element to its right in circular order. Use 0 if absent. Return a Python list in linear time.",
        "assert record_gaps([2,4,1])==[1,0,1]",
        """import itertools
for n in range(1,8):
 for z in itertools.product([-2,0,3],repeat=n):
  a=list(z)
  ans=[next((d for d in range(1,n) if z[(i+d)%n]>v),0) for i,v in enumerate(z)]
  assert record_gaps(a)==ans and tuple(a)==z
assert record_gaps([1]*41000+[2])==list(range(41000,0,-1))+[0]
""",
    ),
    "prefix": vector(
        "sympy",
        "fewest_tiles",
        "returns the minimum number of nonempty contiguous blocks partitioning x such that no block contains both v and -v, counting two zeros as forbidden but a lone zero as valid. Expected linear time.",
        "assert fewest_tiles([1,2,-1])==2",
        """import itertools
for n in range(1,8):
 for z in itertools.product([-2,0,2],repeat=n):
  a=list(z)
  def valid(t):return all(u+v for u,v in itertools.combinations(t,2))
  d=[0]
  for j in range(1,n+1):d.append(1+min(d[i] for i in range(j) if valid(z[i:j])))
  assert fewest_tiles(a)==d[-1] and tuple(a)==z
assert fewest_tiles(list(range(47000)))==1
""",
    ),
    "projection": vector(
        "sklearn",
        "clip_mass",
        "returns a NumPy vector, the Euclidean projection of x onto the probability simplex (nonnegative, sum 1). Stable for large common offsets. O(n log n) or better.",
        "assert np.allclose(clip_mass(np.array([2.,0.])),[1.,0.])",
        """rng=np.random.default_rng(413)
for n in [1,2,7,31,5000]:
 for z in [rng.normal(size=n),np.full(n,1e15),np.arange(n)*0.25+1e14,np.repeat([-3.,-4.],n)]:
  x=z.copy()
  p=clip_mass(x)
  assert isinstance(p,np.ndarray) and p.shape==x.shape and np.array_equal(x,z)
  assert np.min(p)>=-1e-10 and abs(p.sum()-1)<1e-7
  u=x-x.max()
  assert np.allclose(p,np.maximum(u+p[u.argmax()],0),atol=1e-7)
""",
    ),
    "deviance": vector(
        "sklearn",
        "loo_mean",
        "returns a float NumPy vector of leave-one-out means of x. For a singleton return [0.0]. Linear time. Accurate even when removing a single dominant outlier reveals tiny terms.",
        "assert np.allclose(loo_mean(np.array([1.,2.,3.])),[2.5,2.,1.5])",
        """import math
rng=np.random.default_rng(526)
for n in range(1,36):
 z=rng.normal(size=n)
 for v in [z,z*1e-20,np.r_[1e20,z],np.r_[z,1e25],np.r_[1e24,z,-1e24]]:
  x=v.copy()
  p=loo_mean(x)
  ref=[math.fsum(np.delete(v,i))/max(1,len(v)-1) for i in range(len(v))]
  assert isinstance(p,np.ndarray) and p.dtype.kind=='f' and p.shape==v.shape and np.array_equal(v,x)
  np.testing.assert_allclose(p,ref,rtol=1e-7,atol=1e-30)
x=np.arange(50000.)
np.testing.assert_allclose(loo_mean(x),(x.sum()-x)/49999)
""",
    ),
    "nested": theorem(
        "(a b c : Nat) (h : a + 2*b ≤ c) : ∃ t : Nat, a + b + t = c ∧ b ≤ t"
    ),
    "revmap": theorem(
        "(xs ys : List Nat) (f : Nat → Nat) : ((xs.reverse ++ ys).map f).reverse = (ys.map f).reverse ++ xs.map f"
    ),
    "parity": theorem(
        "(n : Nat) : (∃ k : Nat, n = k + k) ∨ (∃ k : Nat, n = k + k + 1)"
    ),
    "step": vector(
        "pandas",
        "step_cut",
        "returns the zero-based start index of the longest contiguous window whose maximum minus minimum is at most 2. Prefer the latest start in a tie. Linear time.",
        "assert step_cut([0,5,6])==1",
        """import itertools
for n in range(1,8):
 for z in itertools.product([-2,0,2],repeat=n):
  a=list(z)
  ans=max((j-i,i) for i in range(n) for j in range(i+1,n+1) if max(z[i:j])-min(z[i:j])<=2)[1]
  assert step_cut(a)==ans and tuple(a)==z
assert step_cut([2]*45000)==0
""",
    ),
    "ranks": vector(
        "sklearn",
        "fractional_cdf",
        "returns a float NumPy vector p, with p[i] equal to the fraction of samples strictly below x[i] plus half the fraction equal to x[i]. Preserve input order. O(n log n) or better.",
        "assert np.allclose(fractional_cdf(np.array([1.,2.])),[.25,.75])",
        """rng=np.random.default_rng(123)
for n in [1,2,3,7,30,50]:
 for v in [rng.normal(size=n),rng.integers(-2,3,size=n).astype(float),np.ones(n)]:
  z=v.copy()
  p=fractional_cdf(z)
  assert isinstance(p,np.ndarray) and p.shape==z.shape and np.array_equal(v,z)
  np.testing.assert_allclose(p,[np.mean(v<i)+.5*np.mean(v==i) for i in v])
x=np.tile([0.,-1.,-1.,2.],15000)
np.testing.assert_allclose(fractional_cdf(x),np.tile([.625,.25,.25,.875],15000))
""",
    ),
}
