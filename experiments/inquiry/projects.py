"""Fresh tasks, real installed packages, real data and a kernel-checked theorem."""

from unittest.mock import patch

from experiments.probe_swarm import projects as base

SEEDS = (10711, 21089, 35023, 37889, 72019)
CASES = ("httpx", "penguins", "reserve")
SWE = {
    "httpx": (
        "_models.py",
        "tokens.py",
        """Build httpx/tokens.py for a reversible ASCII envelope.
def encode(items) takes a single-pass iterable of Unicode strings. Encode each item as lower-case UTF-8 hex using s.encode().hex(), append a dot after each, concatenate as str. Empty input gives empty text.
def decode(text) returns the list of original strings, preserving empty entries. One dot terminates each item. Empty text yields []. Reject missing final dot for nonempty text with ValueError.
decode(encode(x)) == x for all lists of strings.
assert encode([""]) == "."
assert decode("..") == ["",""]
""",
        """from httpx.tokens import encode,decode
assert encode(iter(['A','b']))=='41.62.'
assert decode('41.62.')==['A','b']
""",
        """assert encode(iter(['','é','.']))=='.c3a9.2e.'
assert decode('')==[] and decode('f09f9a80..')==['🚀','']
try:decode('61')
except ValueError:pass
else:raise AssertionError
""",
    )
}
ML = {
    "penguins": (
        *base.ML["penguins"][:2],
        0.87,
        """Classify penguins by one nearest training row with Euclidean distance. Use NumPy.
def transform(X, Z) returns two float matrices standardized with training column means and population standard deviations. Replace zero standard deviations with one.
def predict(X, y, X_test) computes A,B = transform(X, X_test). Return y indexed by nearest row of A for each row in B, first row wins ties. No mutation. Support any positive feature count.
transform(X, Z) is batch invariant.
predict(X, y, Z) is batch invariant.
predict(X, y, Z) chooses the first label when all training rows are identical.
""",
    )
}
PUBLIC = {
    "penguins": """p,q=transform(np.array([[0.,2.],[2.,4.]]),np.array([[2.,2.]]))
assert np.allclose(p,[[-1,-1],[1,1]]) and np.allclose(q,[[1,-1]])
"""
}
HIDDEN = {
    "penguins": """p,q=transform(np.array([[1.,2.],[1.,4.]]),np.array([[4.,1.]]))
assert np.allclose(q,[[3,-2]])
assert list(predict(np.array([[0.],[8.]]),np.array([17,-4]),np.array([[4.],[8.]])))==[17,-4]
"""
}
PROOFS = {
    "reserve": (
        "delegation/Reserve.lean",
        "Delegation",
        """theorem projectGoal {cap keep : Nat} {u : Usage} (h : Reachable cap keep u)
    (room : 0 < auxiliaryLeft cap keep u) :
    Reachable cap keep ⟨u.main, u.aux + 1⟩ ∧
    u.aux + keep + 1 ≤ cap ∧
    u.aux + u.main + min 3 keep + 1 ≤ cap := by""",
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
