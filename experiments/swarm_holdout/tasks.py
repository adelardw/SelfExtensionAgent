"""One fixed transfer panel. Only Case.goal and the public checks go to solvers."""

from experiments.field_trial.tasks import Case

CASES = {
    "frontier": Case(
        "networkx",
        "swe",
        "networkx/algorithms/frontier_plan.py",
        "networkx/algorithms/dag.py",
        """Implement incremental rebuild scheduling using networkx. Input nodes are distinct strings in priority order, edges (u,v) say u precedes v, changed is a subset of nodes. All three are potentially one-shot iterators.
def rebuild(nodes, edges, changed) returns a list of lists. Schedule exactly the changed nodes and all their descendants. At each step take ALL remaining nodes with no remaining scheduled predecessors, in original priority order. Ignore cycles outside the affected subgraph. Raise ValueError for cycles in it or any unknown endpoint or changed node. Repeated edges and changes are allowed.""",
        """from solution import rebuild
assert rebuild(['b','a','c','d'],[('a','c'),('b','c')],['a'])==[['a'],['c']]
assert rebuild(['d','b','a','c'],[('a','c'),('b','c')],['a','b','d'])==[['d','b','a'],['c']]
""",
        """v=list('edcba')
e=[('a','b'),('b','c'),('a','b'),('d','e'),('e','d')]
assert rebuild(iter(v),iter(e),iter('aba'))==[['a'],['b'],['c']]
assert rebuild(v,e,[])==[]
for edges,changed in [(e,['d']),([('c','c')],['c']),([('a','z')],[]),([],['x'])]:
 try:rebuild(v,edges,changed)
 except ValueError:pass
 else:raise AssertionError
for n in range(1,14):
 ids=[str(i) for i in range(n)]
 assert rebuild(ids[::-1],list(zip(ids,ids[2:])),ids[:2])==[ids[i:i+2][::-1] for i in range(0,n,2)]
""",
    ),
    "dense": Case(
        "pandas",
        "swe",
        "pandas/core/signed_blocks.py",
        "pandas/core/algorithms.py",
        """Provide deterministic runs of exact Python integers (arbitrary precision).
def canonical(x) returns a new list sorted by absolute value, with negative before positive ties.
def offsets(x) returns a list of (absolute value, inclusive start, exclusive stop) tuples for the runs in canonical(x). Do not merge distinct large values or use floats.
sorted(canonical(x)) == sorted(x) for all lists of integers.
canonical(canonical(x)) == canonical(x) for all lists of integers.""",
        """from solution import canonical,offsets
assert canonical([2,-1,0,-2])==[0,-1,-2,2]
assert offsets([3,-3,1])==[(1,0,1),(3,1,3)]
""",
        """from itertools import product
for x in [[],[2**90+1,-2**90,2**90,2**90+1]]+[list(t) for t in product(range(-2,3),repeat=4)]:
 z=x[:]; y=canonical(x); r=offsets(x)
 assert y==sorted(z,key=lambda i:(abs(i),i)) and x==z and y is not x
 assert r==[(v,sum(abs(i)<v for i in z),sum(abs(i)<=v for i in z)) for v in sorted(set(map(abs,z)))]
""",
    ),
    "frames": Case(
        "sympy",
        "swe",
        "sympy/utilities/text_frames.py",
        "sympy/utilities/iterables.py",
        """Implement a strict stream codec without external serialization.
def pack(x) concatenates records of ASCII decimal code point count, colon, then the original string. No leading zero except 0. No terminator.
def unpack(s) parses the whole stream to a list. Raise ValueError on any malformed input, including signed lengths, whitespace in lengths, non-ASCII digits, noncanonical zeros, truncation or garbage. Empty stream means empty list.
unpack(pack(x)) == x for all lists of strings.""",
        """from solution import pack,unpack
assert pack(['','ab','é'])=='0:2:ab1:é'
assert unpack('2:::1:x')==['::','x']
try:unpack('2:x')
except ValueError:pass
else:raise AssertionError
""",
        r"""for s in ('+1:x','01:y','٢:xx','-1:x',' 1:y','1:z0','1:a!','00:',':','2:abc','0:3:hi','1_0:abcdefghij'):
 try:unpack(s)
 except ValueError:pass
 else:raise AssertionError(s)
for items in ([],['𝛑','',':2\n','é\u0301','12:','\x00'],[':']*1500):
 s=''.join(str(len(v))+':'+v for v in items)
 assert pack(items)==s and unpack(s)==items
""",
    ),
    "reliability": Case(
        "sklearn",
        "ml",
        "sklearn/metrics/weighted_reliability.py",
        "sklearn/metrics/_classification.py",
        """Binary classification calibration. Inputs are equal length 1d sequences, targets 0/1, probabilities in [0,1], weights finite nonnegative. n is a positive integer.
def table(y, p, w, n) returns float ndarray shape (n,3), rows (weight sum, weighted mean probability, weighted mean target). Use equal width bins indexed by min(floor(n*p),n-1). Zero-weight bins have three zeros.
def gap(y, p, w, n) calls table and returns the mean absolute difference of the two means weighted by bin mass. Raise ValueError if total mass is zero. No sklearn calibration_curve.""",
        """from solution import table,gap
import numpy as np
x=([0,1,0],[0,.5,1],[1,1,1],2)
np.testing.assert_allclose(table(*x),[[1,0,0],[2,.75,.5]])
assert abs(gap(*x)-1/6)<1e-8
""",
        """g=np.random.default_rng(216)
for n in (1,2,4,9):
 p=np.r_[g.random(17),np.arange(n+1)/n]; w=g.integers(0,5,len(p)); y=g.integers(0,2,len(p))
 ref=np.zeros((n,3))
 for a,b,c in zip(p,w,y):ref[min(int(n*a),n-1)]+=np.array([b,b*a,b*c])
 ref[:,1:]/=np.maximum(ref[:,:1],1)
 t=table(y,p,w,n)
 assert isinstance(t,np.ndarray) and t.dtype.kind=='f'
 np.testing.assert_allclose(t,ref)
 assert np.isclose(gap(y,p,w,n),np.average(abs(ref[:,1]-ref[:,2]),weights=ref[:,0]))
np.testing.assert_array_equal(table([1],[.3],[0],3),np.zeros((3,3)))
try:gap([1],[.1],[0],2)
except ValueError:pass
else:raise AssertionError
""",
    ),
    "robust": Case(
        "sklearn",
        "ml",
        "sklearn/preprocessing/robust_projection.py",
        "sklearn/preprocessing/_data.py",
        """For 2D numeric arrays, implement leakage-free scaling for held-out rows. At least one training row, same positive column count, no infinities. Use NumPy.
def fit(X) returns a tuple of 1D arrays (median, scale) per training column ignoring NaNs. Scale = linearly interpolated 75th minus 25th percentile. All missing column has center 0. Replace zero or missing scale by 1.
def transform(X, Z) calls fit, fills missing Z entries with training centers, centers and divides, then clips to [-3,3]. Preserve shape, return floating ndarray, including for no query rows.
transform(X, Z) is batch invariant.""",
        """from solution import fit,transform
import numpy as np
X=np.array([[0,1],[2,1],[4,1]])
np.testing.assert_allclose(fit(X),[[2,1],[2,1]])
np.testing.assert_allclose(transform(X,np.array([[4,2],[20,1]])),[[1,1],[3,0]])
""",
        """g=np.random.default_rng(663)
for n in (1,4,15):
 X=g.normal(size=(n,4));X[:,0]=np.nan;X[:,1]=17;X[::2,2]=np.nan
 z=g.normal(size=(n+2,4));z[0,:]=np.nan
 a,b=X.copy(),z.copy()
 ref=np.array([np.percentile(v[~np.isnan(v)],[25,50,75]) if np.isfinite(v).any() else [0,0,0] for v in X.T]).T
 q,m,r=ref;scale=np.where(q==r,1,r-q)
 np.testing.assert_allclose(fit(X),[m,scale])
 np.testing.assert_allclose(transform(X,z),np.nan_to_num((b-m)/scale).clip(-3,3))
 assert np.array_equal(a,X,equal_nan=True) and np.array_equal(b,z,equal_nan=True)
 assert transform(X,z[:0]).shape==(0,4)
""",
    ),
    "prototype": Case(
        "sklearn",
        "ml",
        "sklearn/metrics/centroid_rule.py",
        "sklearn/metrics/pairwise.py",
        """Nearest class centroid with integer labels, no class priors. Finite 2D inputs, at least one training row, query may be empty.
def centers(X, y) returns sorted unique labels and float ndarray of arithmetic class means in that order. Accept arrays.
def predict(X, y, Z) calls centers and returns a 1D ndarray, choosing the class of minimum squared Euclidean distance and smallest numeric label on an exact tie. Avoid allocating 3D arrays. Handle large integer coordinates safely.
predict(X, y, Z) is batch invariant.
predict(X, y, Z) chooses the smallest label when all training rows are identical.""",
        """from solution import centers,predict
import numpy as np
X=np.array([[0],[2],[4]])
y=np.array([5,5,-3])
np.testing.assert_array_equal(predict(X,y,np.array([[1],[4]])),[5,-3])
""",
        """g=np.random.default_rng(501)
for d in (1,3,7):
 x=g.integers(-100000,100000,(18,d),dtype=np.int32);y=g.choice([-5,2,42],18);z=g.integers(-100000,100000,(12,d),dtype=np.int32)
 a,b=centers(x,y);labels=np.unique(y); c=[np.mean(x[y==i],axis=0) for i in labels]
 np.testing.assert_array_equal(a,labels);np.testing.assert_allclose(b,c)
 np.testing.assert_array_equal(predict(x,y,z),[min((np.sum((v-m)**2),i) for i,m in zip(labels,c))[1] for v in z])
 assert predict(x,y,z[:0]).shape==(0,)
np.testing.assert_array_equal(predict(np.array([[0],[2]]),np.array([9,-2]),np.array([[1]])),[-2])
""",
    ),
    "mirror": Case(
        "lean",
        "lean",
        "Mirror.txt",
        "src/Init/Data/List/Lemmas.lean",
        """theorem projectGoal (xs ys : List Nat) (f : Nat → Nat) :
    ((xs ++ ys).reverse.map f).reverse = xs.map f ++ ys.map f := by""",
        "",
        "",
    ),
    "splice": Case(
        "lean",
        "lean",
        "Splice.txt",
        "src/Init/Data/List/TakeDrop.lean",
        """theorem projectGoal (xs : List Nat) (m n : Nat) :
    xs.take m ++ (xs.drop m).take n ++ xs.drop (m + n) = xs := by""",
        "",
        "",
    ),
    "zipmap": Case(
        "lean",
        "lean",
        "ZipMap.txt",
        "src/Init/Data/List/Zip.lean",
        """theorem projectGoal (xs ys : List Nat) (f g : Nat → Nat) :
    (xs.map f).zip (ys.map g) = (xs.zip ys).map (fun p => (f p.1, g p.2)) := by""",
        "",
        "",
    ),
}
