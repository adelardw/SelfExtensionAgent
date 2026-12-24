"""Fresh tasks for a second, separately reported trial."""

from unittest.mock import patch

from .. import projects as base

SEEDS = (5119, 9371, 13591, 28549, 45491)
CASES = ("starlette", "digits", "queue")
SWE = {
    "starlette": (
        "responses.py",
        "events.py",
        """Build starlette/events.py with two functions for URL encoded event names.
def dump(items) returns text. Encode each string separately with urllib.parse.quote(s, safe='') then append one LF per item. Empty input gives empty text. Input can be a generator.
def load(text) returns the list of strings by splitting on LF, removing exactly one final LF if present, decoding each item with urllib.parse.unquote. Preserve empty names. Empty input gives an empty list.
load(dump(x)) == x for all lists of strings.
assert dump([]) == ""
assert load("") == []
""",
        """from starlette.events import dump,load
assert dump(['a'])=='a'+chr(10)
assert load('a'+chr(10))==['a']
""",
        """assert dump(iter(['é','']))=='%C3%A9'+chr(10)*2
assert load('a+b')==['a+b']
assert dump(['/'])=='%2F'+chr(10)
assert load(dump(['x'+chr(10)+'y','"','']))==['x'+chr(10)+'y','"','']
""",
    )
}
ML = {
    "digits": (
        *base.ML["digits"][:2],
        0.90,
        """Recognize handwritten digits by binary pixel agreement. Use numpy only.
def transform(X, Z) returns two float matrices, 1 for entries strictly above 7, otherwise 0.
def predict(X, y, X_test) uses transform and returns the original label of the nearest training row by Hamming distance for each test row. First row wins ties. Matrices may have any positive feature count.
transform(X, Z) is batch invariant.
predict(X, y, Z) is batch invariant.
predict(X, y, Z) chooses the first label when all training rows are identical.
""",
    )
}
PUBLIC = {
    "digits": """p,q=transform(np.array([[7.,8.]]),np.array([[10.,0.]]))
assert np.array_equal(p,[[0.,1.]]) and np.array_equal(q,[[1.,0.]])
"""
}
HIDDEN = {
    "digits": """p,q=transform(np.array([[7.1,7.]]),np.ones((2,2)))
assert p.dtype.kind=='f' and q.dtype.kind=='f' and np.array_equal(p,[[1.,0.]])
assert list(predict(np.array([[9.,1.],[2.,8.]]),np.array([41,-13]),np.array([[2.,1.],[1.,11.]])))==[41,-13]
"""
}
PROOFS = {
    "queue": (
        "swarm_feedback/Serial.lean",
        "Serial",
        """theorem projectGoal {J R : Type} (api : J → R) (xs ys : List J) (seen : List R) :
    queue api (xs ++ ys) seen = queue api xs seen ++ ys.map api ∧
    (queue api xs seen).length + ys.length = (queue api (xs ++ ys) seen).length := by""",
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
