from unittest.mock import patch

from experiments.probe_swarm import projects as base

SEEDS = (61441, 63029, 62327, 65053, 70451)
CASES = ("httpx", "penguins", "gate")
SWE = {
    "httpx": (
        "_models.py",
        "pagination.py",
        """Build pure helpers for HTTPX pagination in httpx/pagination.py. Use exact integer arithmetic, never floats. Require positive size and nonnegative count or offset, raising ValueError on violations.
def pages(count, size) returns the number of pages of given size needed for count items. Zero items need zero pages.
def spans(count, size) returns a list of half-open (start,stop) tuples for these pages, with last stop clipped to count. Call pages.
def locate(offset, size) returns (zero_based_page, zero_based_index_within_page) for an offset.
assert pages(0, 7) == 0
assert pages(8, 3) == 3
assert locate(7, 3) == (2,1)
""",
        """from httpx.pagination import pages,spans,locate
assert pages(count=7,size=2)==4
assert spans(count=3,size=2)==[(0,2),(2,3)]
assert locate(offset=9,size=3)==(3,0)
""",
        """assert pages(2**90+1,2)==2**89+1
for n in range(14):
    for k in range(1,7):
        assert spans(n,k)==[(i,min(i+k,n)) for i in range(0,n,k)]
        assert pages(n,k)==len(spans(n,k))
        assert locate(n,k)==divmod(n,k)
for f in (pages,spans,locate):
    for args in ((-1,2),(0,0),(2,-1)):
        try:f(*args)
        except ValueError:pass
        else:raise AssertionError
""",
    )
}
ML = {
    "penguins": (
        *base.ML["penguins"][:2],
        0.88,
        """Classify penguins using a class prototype defined as the coordinate-wise median. Preserve keyword arguments.
def transform(X, Z) returns two matrices after subtracting the training column median and dividing by the training interquartile range (75th minus 25th percentile, linear interpolation, use one for zero range).
def predict(X, y, X_test) uses transform and returns original labels of nearest class prototypes by squared Euclidean distance. On equal distances use smallest label. Accept any positive number of columns.
transform(X, Z) is batch invariant.
predict(X, y, Z) is batch invariant.
predict(X, y, Z) chooses the smallest label when all training rows are identical.
""",
    )
}
PUBLIC = {
    "penguins": """a,b=transform(X=np.array([[0.],[2.],[6.]]),Z=np.array([[8.]]))
assert np.allclose(a,[[-2/3],[0],[4/3]]) and np.allclose(b,[[2.]])
"""
}
HIDDEN = {
    "penguins": """assert list(predict(X=np.array([[0.],[0.],[100.],[6.],[6.],[6.]]),y=np.array([8,8,8,-2,-2,-2]),X_test=np.array([[0.],[3.],[6.]])))==[8,-2,-2]
assert np.allclose(transform(np.ones((4,2)),np.zeros((1,2)))[1],[[-1.,-1.]])
"""
}
PROOFS = {
    "gate": (
        "delegation/Reserve.lean",
        "Delegation",
        """theorem projectGoal {cap keep : Nat} {u : Usage} (h : Reachable cap keep u)
    (room : 0 < auxiliaryLeft cap keep u) :
    u.aux + 1 + keep ≤ cap ∧
    u.main + u.aux + 1 ≤ cap ∧
    Reachable cap keep ⟨u.main + 1, u.aux⟩ := by""",
    )
}


def fixtures():
    return patch.multiple(
        base,
        SEEDS=SEEDS,
        CASES=CASES,
        SWE=SWE,
        ML=ML,
        PROOFS=PROOFS,
        PUBLIC=PUBLIC,
        HIDDEN=HIDDEN,
    )
