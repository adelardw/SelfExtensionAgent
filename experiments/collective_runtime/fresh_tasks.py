"""Fresh extensions for the fixed runtime. Contracts and public assertions only are sent to the harness."""

from experiments.methods.tasks import vector, theorem

CASES = {
    "ridge": vector(
        "pandas",
        "zig_length",
        "returns the length of the longest contiguous run in which adjacent differences are nonzero and alternate sign. A singleton counts as a run. Linear time.",
        "assert zig_length([1,4,0,2])==4",
        """import itertools
for n in range(1,8):
 for z in itertools.product([-3,0,4],repeat=n):
  a=list(z)
  def valid(t):
   d=[y-x for x,y in zip(t,t[1:])]
   return all(d) and all(x*y<0 for x,y in zip(d,d[1:]))
  ans=max(j-i for i in range(n) for j in range(i+1,n+1) if valid(z[i:j]))
  assert zig_length(a)==ans and tuple(a)==z
assert zig_length([3,5]*30000)==60000
""",
    ),
    "pairs": vector(
        "sympy",
        "inside_pairs",
        "returns the number of ordered index pairs i < j where x[i] is twice x[j]. Include negative integers and zeros. Expected linear time.",
        "assert inside_pairs([6,3,9])==1",
        """import itertools
for n in range(1,7):
 for z in itertools.product([-4,-2,0,1,2],repeat=n):
  a=list(z)
  ans=sum(u==2*v for u,v in itertools.combinations(z,2))
  assert inside_pairs(a)==ans and tuple(a)==z
assert inside_pairs([0]*70000)==70000*69999//2
assert inside_pairs([2**100+1,2**99])==0
""",
    ),
    "nearest": vector(
        "pandas",
        "most_frequent_prefix",
        "returns a list with the most frequent value of each nonempty prefix of x, in order of increasing prefix length. At equal frequency choose the value whose first appearance was earliest in x. Expected linear time.",
        "assert most_frequent_prefix([1,2,2])==[1,1,2]",
        """import itertools
for n in range(1,8):
 for z in itertools.product([-5,0,3],repeat=n):
  a=list(z)
  expected=[max(z[:j],key=z[:j].count) for j in range(1,n+1)]
  assert most_frequent_prefix(a)==expected and tuple(a)==z
assert most_frequent_prefix(list(range(30000)))==[0]*30000
""",
    ),
    "weights": vector(
        "sklearn",
        "mass_entropy",
        "returns a scalar, Shannon entropy in nats of softmax(x). Compute stably, including very large logits and very negative logits.",
        "assert np.isclose(mass_entropy(np.array([0.,0.])),np.log(2))",
        """import math
rng=np.random.default_rng(814)
for n in [1,2,4,8,121]:
 for z in [rng.normal(size=n),rng.normal(size=n)*2000,np.full(n,-1e16),np.r_[1e20,1e20,-1e20],1e12+rng.normal(size=n)]:
  x=z.copy()
  e=np.exp(z-z.max())
  p=e/e.sum()
  ref=-math.fsum(t*math.log(t) for t in p if t)
  y=mass_entropy(x)
  assert np.ndim(y)==0 and np.isclose(y,ref,rtol=1e-8,atol=1e-10) and np.array_equal(x,z)
""",
    ),
    "loss": vector(
        "sklearn",
        "smooth_penalty",
        "returns a NumPy vector containing the pseudo-Huber loss sqrt(1+t*t)-1 for each element t in x. Stable relative accuracy is important for small and large magnitudes.",
        "assert np.allclose(smooth_penalty(np.array([0.,1.])),[0.,np.sqrt(2)-1])",
        """from decimal import Decimal,getcontext
getcontext().prec=100
v=np.array([0.,-1.,-1e-12,1e-15,1e-5,1e14,1e158,-1e170,5.2,-4.])
for z in [v,*[v[i:i+1] for i in range(len(v))]]:
 x=z.copy()
 p=smooth_penalty(x)
 assert np.array_equal(x,z) and isinstance(p,np.ndarray) and p.shape==x.shape
 np.testing.assert_allclose(p,[float((Decimal(float(t))**2+1).sqrt()-1) for t in z],rtol=1e-8,atol=0.)
""",
    ),
    "balance": vector(
        "sklearn",
        "tile_weights",
        "returns a NumPy vector of sample weights. Give each distinct value equal total weight, split equally among its occurrences. Weights must sum to 1. Preserve input order.",
        "assert np.allclose(tile_weights(np.array([3.,7.,3.])),[.25,.5,.25])",
        """rng=np.random.default_rng(933)
for n in [1,2,5,21,121]:
 for z in [rng.normal(size=n),rng.integers(-2,3,size=n).astype(float),np.ones(n),np.array([.1,.1,.10000001,-0.,0.])]:
  x=z.copy()
  p=tile_weights(x)
  assert np.array_equal(x,z) and isinstance(p,np.ndarray) and p.shape==x.shape
  assert abs(p.sum()-1)<1e-9 and np.min(p)>0
  for t in set(z):
   group=p[z==t]
   assert np.allclose(group,group[0]) and np.isclose(group.sum(),1/len(set(z)))
""",
    ),
    "bounds": theorem(
        "(a b c : Nat) (hab : a ≤ b) (hbc : b < c) : 2*a + 2 ≤ b + c + 1"
    ),
    "morphism": theorem(
        "(xs : List Nat) (f g : Nat → Nat) : (xs.map f).reverse.map g = xs.reverse.map (fun x => g (f x))"
    ),
    "fusion": theorem("(a b c : Prop) : (a → b ∧ c) ↔ ((a → b) ∧ (a → c))"),
}
