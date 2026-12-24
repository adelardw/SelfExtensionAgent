"""New single-file extensions. Controls live outside the workspace."""

from experiments.methods.tasks import theorem, vector

CASES = {
    "nearest": vector(
        "pandas",
        "nearest_taller",
        "returns a list of the indices of the nearest strictly greater value on either side of each position. Prefer smaller index on distance ties. Use -1 for missing. Linear time.",
        "assert nearest_taller([3,1,2])==[-1,0,0]",
        """import itertools
for k in range(1,8):
 for z in itertools.product([-2,0,4],repeat=k):
  v=list(z)
  ans=[min(((abs(j-i),j) for j in range(k) if z[j]>z[i]),default=(0,-1))[1] for i in range(k)]
  assert nearest_taller(v)==ans and tuple(v)==z
assert nearest_taller([0]*40000)==[-1]*40000
""",
    ),
    "prefix": vector(
        "sympy",
        "prefix_steps",
        "returns how many nonempty contiguous slices have sum exactly equal to their length. Count overlapping slices separately. Expected linear time.",
        "assert prefix_steps([0,2,1])==3",
        """import itertools
for k in range(1,8):
 for z in itertools.product([-1,1,3],repeat=k):
  v=list(z)
  ans=sum(sum(z[i:j])==j-i for i in range(k) for j in range(i+1,k+1))
  assert prefix_steps(v)==ans and tuple(v)==z
assert prefix_steps([1]*70000)==2450035000
""",
    ),
    "weave": vector(
        "pandas",
        "alternate_signs",
        "returns the longest contiguous length whose adjacent values have opposite strict signs, after optionally deleting at most one element from the input before choosing the segment. A singleton always works. Linear time.",
        "assert alternate_signs([1,-3,0,5])==3",
        """import itertools
for k in range(1,8):
 for z in itertools.product([-2,0,3],repeat=k):
  best=1
  for i in range(k+1):
   w=z[:i]+z[i+1:]
   run=1
   for a,b in zip(w,w[1:]):
    run=run+1 if a*b<0 else 1
    best=max(best,run)
  v=list(z)
  assert alternate_signs(v)==best and tuple(v)==z
assert alternate_signs([-1,1]*17000+[0]+[-2,2]*17000)==68000
""",
    ),
    "projection": vector(
        "sklearn",
        "ball_projection",
        "returns a float NumPy vector, the Euclidean projection onto the closed unit ball. Keep each nonzero component relatively accurate where representable, including for large inputs.",
        "assert np.allclose(ball_projection(np.array([3.,4.])),[0.6,0.8])",
        """import math
for z in [np.array([.03,-.08]), np.zeros(3), np.array([3.e205,-6.e205,5.e-13]), np.array([-1.e-143,2.e-177]),np.random.default_rng(998).normal(size=233)]:
 v=z.copy()
 y=ball_projection(v)
 assert isinstance(y,np.ndarray) and y.shape==z.shape and np.array_equal(v,z)
 np.testing.assert_allclose(y,z/max(1.,math.hypot(*z)),rtol=1.e-10,atol=0.)
""",
    ),
    "scoring": vector(
        "sklearn",
        "log_mixture",
        "returns a NumPy vector of log(0.5*exp(t) + 0.5*exp(-2*t)) for each t in x. Keep absolute error below 1e-10 or relative error below 1e-10.",
        "assert np.allclose(log_mixture(np.array([0.,1.])),[0.,0.3554401710137967])",
        """import math
for z in [np.array([0.]),np.array([7.e160,-7.e151,0.,1.e-13,1.e-6,-1.]),np.random.default_rng(413).normal(size=58)*600]:
 v=z.copy()
 y=log_mixture(v)
 assert isinstance(y,np.ndarray) and y.shape==z.shape and np.array_equal(v,z)
 for t,r in zip(z,y):
  ref=max(t,-2*t)+math.log1p(math.exp(-abs(3*t)))-math.log(2)
  assert math.isclose(r,ref,rel_tol=1.e-10,abs_tol=1.e-10)
""",
    ),
    "quartile": vector(
        "sklearn",
        "midrank",
        "returns a float NumPy vector. At each position return the fraction of strictly smaller input elements plus half the fraction of elements equal to that value. O(n log n) or faster.",
        "assert np.allclose(midrank(np.array([5.,1.])),[0.75,0.25])",
        """import bisect
for z in [np.array([1.]),np.zeros(6),np.array([1.e250,-2.e-151,1.e250,0.]),np.random.default_rng(561).integers(-10000,10000,size=60000).astype(float)]:
 v=z.copy()
 y=midrank(v)
 assert isinstance(y,np.ndarray) and y.shape==z.shape and np.array_equal(v,z)
 w=sorted(z)
 np.testing.assert_allclose(y,[(bisect.bisect_left(w,t)+bisect.bisect_right(w,t))/(2*len(w)) for t in z],rtol=1.e-10,atol=0.)
""",
    ),
    "erase": theorem(
        "(xs ys : List Nat) (k : Nat) : (xs ++ ys).drop (xs.length + k) = ys.drop k"
    ),
    "remainder": theorem(
        "(a b : Nat) (h : a / 4 = b / 4) (g : a % 4 < b % 4) : a < b ∧ b ≤ a + 3"
    ),
    "mirror": theorem(
        "(xs : List Nat) : (xs ++ xs.reverse).reverse = xs ++ xs.reverse"
    ),
}

CONTROL = {
    "nearest": """def nearest_taller(x):
 ans=[-1]*len(x)
 for r in [range(len(x)),reversed(range(len(x)))]:
  s=[]
  for i in r:
   while s and x[s[-1]]<=x[i]: s.pop()
   if s and (ans[i]<0 or abs(s[-1]-i)<abs(ans[i]-i)): ans[i]=s[-1]
   s.append(i)
 return ans""",
    "prefix": """def prefix_steps(x):
 d={0:1}
 n=t=0
 for v in x:
  t+=v-1
  n+=d.get(t,0)
  d[t]=d.get(t,0)+1
 return n""",
    "weave": """def alternate_signs(x):
 a=b=best=1
 for i in range(1,len(x)):
  jump=old+1 if i>1 and x[i-2]*x[i]<0 else 1
  old=a
  a,b=(a+1,max(b+1,jump)) if x[i-1]*x[i]<0 else (1,jump)
  best=max(best,b)
 return best""",
    "projection": """import numpy as np
def ball_projection(x):
 return x/max(1.,np.hypot.reduce(x))""",
    "scoring": """import numpy as np
def log_mixture(x):
 return np.logaddexp(x,-2*x)-np.log(2.)""",
    "quartile": """import numpy as np
def midrank(x):
 v=np.sort(x)
 return (np.searchsorted(v,x)+np.searchsorted(v,x,side="right"))/(2*len(x))""",
    "erase": """  induction xs with
  | nil => simp
  | cons a xs ih =>
    rw [List.length_cons, Nat.succ_add, List.cons_append, List.drop_succ_cons]
    exact ih""",
    "remainder": "  omega",
    "mirror": "  simp",
}
