"""Small full-loop tasks. Originals for regression, new cases for paired transfer."""

from unittest.mock import patch

from experiments.collective import projects as old
from experiments.probe_swarm import projects as base

HELD = ("starlette", "digits", "graph")
CASES = (*HELD, *old.CASES)
SEEDS = (78041, 79133, 79943, 81283, 83207)
SWE = {
    "httpx": (
        *old.SWE["httpx"][:4],
        old.SWE["httpx"][4]
        + """
from unittest.mock import patch
with patch("httpx.pagination.pages", wraps=pages) as spy:
    assert spans(7, 2)==[(0,2),(2,4),(4,6),(6,7)] and spy.called
""",
    ),
    "starlette": (
        "datastructures.py",
        "byte_chunks.py",
        """Create standalone starlette/byte_chunks.py for byte-range downloads, with exact integer arithmetic.
Require positive width and nonnegative length or position, raising ValueError on violations.
def aligned(position, width) returns the greatest multiple of width at or below position.
def windows(length, width) returns a list of inclusive (start,end) tuples of consecutive blocks of at most width bytes covering positions 0 through length-1. Empty input has no blocks.
def requests(length, width) returns a list of byte range header strings, one per window in order, e.g. 'bytes=0-4'. Call windows.
assert aligned(7, 5) == 5
assert requests(2, 4) == ['bytes=0-1']
""",
        """from starlette.byte_chunks import aligned, windows, requests
assert aligned(position=13,width=4)==12
assert windows(length=5,width=3)==[(0,2),(3,4)]
assert requests(length=4,width=3)==['bytes=0-2','bytes=3-3']
""",
        """from unittest.mock import patch
assert aligned(2**90+41,13)==((2**90+41)//13)*13
with patch("starlette.byte_chunks.windows", wraps=windows) as spy:
    assert requests(7,3)==['bytes=0-2','bytes=3-5','bytes=6-6'] and spy.called
for n in range(22):
    for w in range(1,9):
        spans=[(i,min(n,i+w)-1) for i in range(0,n,w)]
        assert windows(n,w)==spans
        assert aligned(n,w)==n-n%w
        assert requests(n,w)==['bytes=%d-%d'%s for s in spans]
for f in (aligned, windows, requests):
    for args in ((0,0),(-2,3),(3,-5)):
        try:f(*args)
        except ValueError:pass
        else:raise AssertionError
""",
    ),
}
ML = old.ML | {
    "digits": (
        *base.ML["digits"][:2],
        0.91,
        """Classify handwritten digits by exact one nearest neighbor.
def transform(X, Z) returns two matrices after dividing each column by the training column maximum absolute value, replacing zero divisors with one. Never clip.
def predict(X, y, X_test) uses transform and finds the single nearest training row by Manhattan distance for each test row. Return original labels. First training row wins ties. Accept any positive number of columns.
transform(X, Z) is batch invariant.
predict(X, y, Z) is batch invariant.
predict(X, y, Z) chooses the first label when all training rows are identical.
""",
    )
}
PUBLIC = old.PUBLIC | {
    "digits": """a,b=transform(X=np.array([[0.,2.],[2.,4.]]),Z=np.array([[4.,1.]]))
assert np.allclose(a,[[0,.5],[1.,1.]]) and np.allclose(b,[[2.,.25]])
"""
}
HIDDEN = old.HIDDEN | {
    "digits": """rng=np.random.default_rng(349)
x=rng.normal(size=(10,6))
x[:,3]=0
z=rng.normal(size=(23,6))
labels=np.arange(10)*13-55
d=np.abs(x).max(0)
d[d==0]=1
a,b=transform(x,z)
assert np.allclose(a,x/d) and np.allclose(b,z/d)
assert list(predict(x,labels,z))==[labels[np.abs((x-v)/d).sum(1).argmin()] for v in z]
assert list(predict(X=np.ones((3,1)),y=np.array([19,-1,5]),X_test=np.zeros((1,1))))==[19]
"""
}
PROOFS = old.PROOFS | {
    "graph": (
        "swarm_trials/Graph.lean",
        "SwarmGraph",
        """theorem projectGoal {p : Parents} {v : Current} {x y z : Nat}
    (xs : List Nat) (hx : x ∈ scan p v xs)
    (edge : y ∈ p x) (rest : Depends p y z) :
    Supported p v x ∧ v z = true := by""",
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
