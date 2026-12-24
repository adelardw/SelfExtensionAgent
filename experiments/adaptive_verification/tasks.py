"""Fresh tasks. Only Case.goal(), public fixtures and unmodified releases enter the workspace."""

from experiments.field_trial.tasks import Case


def vector(repo, name, contract, public, hidden):
    ml = repo == "sklearn"
    folder = (
        "sklearn/metrics"
        if ml
        else "pandas/core"
        if repo == "pandas"
        else "sympy/utilities"
    )
    ref = "_ranking" if ml else "algorithms" if repo == "pandas" else "iterables"
    return Case(
        repo,
        "ml" if ml else "swe",
        f"{folder}/{name}.py",
        f"{folder}/{ref}.py",
        f"def {name}(x) {contract}\n{name}(x) accepts all nonempty {'real vectors' if ml else 'integer lists'}.",
        f"from solution import {name}\n"
        + ("import numpy as np\n" if ml else "")
        + public
        + "\n",
        hidden,
    )


CASES = {
    "distance": vector(
        "pandas",
        "closest_repeat",
        "returns [i,j] minimizing j-i with i<j and x[i]==x[j]. Break ties by largest j. Zero-based. Return [-1,-1] if impossible. Expected linear time.",
        "assert closest_repeat([1,3,1]) == [0,2]",
        """import itertools
for n in range(1,8):
 for x in itertools.product([-2,0,1],repeat=n):
  a=list(x)
  pairs=[(j-i,-j,[i,j]) for i in range(n) for j in range(i+1,n) if x[i]==x[j]]
  assert closest_repeat(a)==(min(pairs)[2] if pairs else [-1,-1])
  assert tuple(a)==x
assert closest_repeat(list(range(45000))+[44])==[44,45000]
""",
    ),
    "intervals": vector(
        "sympy",
        "distinct_subtotals",
        "returns the number of contiguous nonempty subarrays having pairwise distinct entries and even sum. Count by positions. Expected linear time.",
        "assert distinct_subtotals([1,2,3])==2",
        """import itertools
for n in range(1,7):
 for x in itertools.product([-2,-1,0,1],repeat=n):
  a=list(x)
  expected=sum(len(set(s))==len(s) and sum(s)%2==0 for i in range(n) for j in range(i+1,n+1) for s in [x[i:j]])
  assert distinct_subtotals(a)==expected and tuple(a)==x
assert distinct_subtotals([0]*50000)==50000
assert distinct_subtotals(list(range(0,60000,2)))==30000*30001//2
""",
    ),
    "percentiles": vector(
        "sklearn",
        "excluded_percentiles",
        "returns a float NumPy vector. Element i is the fraction of all OTHER entries strictly below x[i], plus half the fraction of OTHER entries equal to x[i]. Return [0.5] for a singleton. O(n log n) time, O(n) memory.",
        "np.testing.assert_allclose(excluded_percentiles(np.array([2.,1.,3.])),[.5,0,1])",
        """import itertools
for n in range(1,7):
 for t in itertools.product([-1.5,0.,20.],repeat=n):
  a=np.array(t)
  expected=[(sum(v<z for v in t)+0.5*(t.count(z)-1))/(n-1) if n>1 else .5 for z in t]
  b=excluded_percentiles(a)
  assert isinstance(b,np.ndarray) and b.dtype.kind=='f'
  np.testing.assert_allclose(b,expected)
  np.testing.assert_array_equal(a,t)
a=np.arange(4096,dtype=float)[::-1]
np.testing.assert_allclose(excluded_percentiles(a),a/4095)
""",
    ),
    "energy": vector(
        "sklearn",
        "running_rms",
        "returns a float NumPy vector of root mean squares of successive prefixes, including the current value. Finite answers must stay accurate for very small and very large finite inputs. Linear time.",
        "np.testing.assert_allclose(running_rms(np.array([3.,4.])),[3.,np.sqrt(12.5)])",
        """import math
for t in [[0.],[-5.],[0,0,-2.,4.],[-1e-250,2e-250,0],[1e280,1e280,1e-200,-1e281],[1e-200,1e230,0.]]:
 a=np.array(t)
 b=running_rms(a)
 assert isinstance(b,np.ndarray) and b.dtype.kind=='f'
 np.testing.assert_allclose(b,[math.hypot(*t[:j])/math.sqrt(j) for j in range(1,len(t)+1)],rtol=1e-9,atol=0.)
 np.testing.assert_array_equal(a,t)
np.testing.assert_allclose(running_rms(np.full(24000,-3.)),3.)
""",
    ),
    "append": Case(
        "lean",
        "lean",
        "proof.txt",
        "src/Init/Data/List/Lemmas.lean",
        """theorem projectGoal (xs ys : List Nat) (k : Nat) :
    ((xs ++ ys).reverse).count k = xs.count k + ys.count k ∧
    (xs.reverse ++ ys.reverse).reverse = ys ++ xs := by""",
        "",
        "",
    ),
    "suffix": Case(
        "lean",
        "lean",
        "proof.txt",
        "src/Init/Data/List/TakeDrop.lean",
        """theorem projectGoal (xs : List Nat) (i j : Nat) (h : i ≤ j) :
    ((xs.drop i).take (j - i)) ++ xs.drop j = xs.drop i ∧
    (xs.drop i).length ≤ (xs.take i ++ xs.drop i).length := by""",
        "",
        "",
    ),
}
