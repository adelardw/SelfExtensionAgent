"""Fresh extensions for numeric list and vector contracts. No candidate-dependent inputs."""

from experiments.field_trial.tasks import Case


def make(repo, name, description, example, hidden):
    ml = repo == "sklearn"
    folder, reference = {
        "pandas": ("pandas/core", "pandas/core/algorithms.py"),
        "sympy": ("sympy/utilities", "sympy/utilities/iterables.py"),
        "sklearn": (
            "sklearn/preprocessing",
            "sklearn/preprocessing/_target_encoder.py",
        ),
    }[repo]
    public = f"from solution import {name}\n"
    if ml:
        public += "import numpy as np\n"
    domain = "real vectors" if ml else "integer lists"
    spec = f"def {name}(x) {description}\n{name}(x) accepts all nonempty {domain}."
    return Case(
        repo,
        "ml" if ml else "swe",
        f"{folder}/{name}.py",
        reference,
        spec,
        public + example + "\n",
        hidden,
    )


CASES = {
    "span": make(
        "pandas",
        "balanced_span",
        "returns the length of the longest contiguous region containing equally many strictly positive and strictly negative entries. Zeros count toward length only. Return zero if no nonempty region qualifies. Linear time.",
        "assert balanced_span([2,-1,3])==2",
        """import random
r=random.Random(3101)
for n in range(1,36):
 for a in [r.choices(range(-2,3),k=n),[0]*n,[5]*n]:
  sign=[(v>0)-(v<0) for v in a]
  assert balanced_span(a)==max((j-i for i in range(n) for j in range(i+1,n+1) if sum(sign[i:j])==0),default=0)
assert balanced_span([4,0,-1]*12000)==36000
""",
    ),
    "inversions": make(
        "sympy",
        "weak_inversions",
        "counts pairs i<j with x[i] >= x[j], including equal values. Return an exact Python integer. O(n log n) time or better.",
        "assert weak_inversions([4,1,3,2])==4",
        """import random
r=random.Random(3102)
for n in range(1,65):
 a=r.choices([-10**40,-1,0,1,10**40],k=n)
 got=weak_inversions(a)
 assert type(got) is int and got==sum(v>=u for i,v in enumerate(a) for u in a[i+1:])
assert weak_inversions([7]*30000)==30000*29999//2
""",
    ),
    "rotation": make(
        "sympy",
        "rotation_offset",
        "returns the smallest zero-based starting index of a lexicographically minimal cyclic rotation of x. If several rotations tie return their first position. Linear time, including on periodic data.",
        "assert rotation_offset([3,1,2])==1",
        """from itertools import product
for n in range(1,7):
 for a in product([-7,0,8],repeat=n):
  assert rotation_offset(list(a))==min(range(n),key=lambda j:a[j:]+a[:j])
assert rotation_offset([7,-2,4]*10000)==1
""",
    ),
    "rectangle": make(
        "pandas",
        "positive_area",
        "returns the largest area of an axis-aligned rectangle inside the bar chart whose unit-width heights are max(value,0). Bars in a rectangle must be consecutive. Return 0 if all bars have zero height. Linear time.",
        "assert positive_area([2,1,4,4])==8",
        """import random
r=random.Random(3103)
for n in range(1,36):
 a=r.choices(range(-4,7),k=n)
 assert positive_area(a)==max(max(min(a[i:j]),0)*(j-i) for i in range(n) for j in range(i+1,n+1))
assert positive_area(list(range(1,30001)))==15000*15001
""",
    ),
    "isotonic": make(
        "sklearn",
        "monotone_fit",
        "takes a 1D NumPy array and returns its least squares nondecreasing fit with unit weights in input order, a float array of identical shape. Linear time. Finite values only.",
        "np.testing.assert_allclose(monotone_fit(np.array([2.,0.,3.])),[1.,1.,3.])",
        """r=np.random.default_rng(3111)
for n in range(1,16):
 for x in (r.normal(size=n),r.integers(-4,5,n),-np.arange(n)):
  got=monotone_fit(x)
  assert got.shape==x.shape and got.dtype.kind=='f'
  ref=[max(min(x[a:b+1].mean() for b in range(i,n)) for a in range(i+1)) for i in range(n)]
  np.testing.assert_allclose(got,ref,atol=1e-8)
""",
    ),
    "jackknife": make(
        "sklearn",
        "jackknife_medians",
        "takes a finite 1D NumPy vector. Return a 1D float NumPy array with the median of all other entries at each position. The median of an even number of entries averages the central two. For a singleton return [0.] as an array. O(n log n) time or better, O(n) space.",
        "np.testing.assert_allclose(jackknife_medians(np.array([1.,2.,3.,4.])),[3.,3.,2.,2.])",
        """r=np.random.default_rng(3112)
for n in range(1,38):
 for x in (r.normal(size=n)[::-1],r.integers(-4,5,n)):
  got=jackknife_medians(x)
  assert got.shape==x.shape and got.dtype.kind=='f'
  ref=[np.median(np.delete(x,i)) for i in range(n)] if n>1 else [0.]
  np.testing.assert_allclose(got,ref,atol=1e-8)
""",
    ),
    "logmass": make(
        "sklearn",
        "excluded_logmass",
        "takes a finite 1D NumPy array of log weights and returns a float NumPy vector of the same shape. At position i return the natural log of the sum of exp(x[j]) over j!=i. Return [0.] as an array for a singleton. Use O(n) work and remain accurate when entries differ by thousands.",
        "np.testing.assert_allclose(excluded_logmass(np.array([0.,0.,0.])),[0.69314718056,0.69314718056,0.69314718056])",
        """r=np.random.default_rng(3113)
for n in range(1,25):
 for x in (r.normal(size=n),r.integers(-6000,6001,n),np.arange(n)*1500.):
  got=excluded_logmass(x)
  assert got.shape==x.shape and got.dtype.kind=='f'
  ref=[np.logaddexp.reduce(np.delete(x,i).astype(float)) for i in range(n)] if n>1 else [0.]
  np.testing.assert_allclose(got,ref,atol=1e-8)
""",
    ),
    "robust": make(
        "sklearn",
        "trimmed_residuals",
        "takes a finite 1D NumPy array. Sort the values and trim exactly floor(n/4) observations from each end, even with ties. Subtract the remaining mean from each ORIGINAL value and divide by the population standard deviation of the retained values. If the denominator is zero, return all zeros. Return a 1D float NumPy array in input order.",
        "np.testing.assert_allclose(trimmed_residuals(np.array([0.,1.,2.,3.])),[-3.,-1.,1.,3.])",
        """r=np.random.default_rng(3114)
for n in range(1,37):
 for x in (r.normal(size=n),r.integers(-1,2,n),np.ones(n)*2):
  got=trimmed_residuals(x)
  assert got.shape==x.shape and got.dtype.kind=='f'
  k=n//4
  y=np.array(sorted(x)[k:n-k])
  ref=(x-y.mean())/y.std() if y.std()>0 else np.zeros(n)
  np.testing.assert_allclose(got,ref,atol=1e-8)
""",
    ),
}
