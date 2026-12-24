from unittest.mock import patch

from ...probe_swarm import projects as base

SEEDS = (7541, 9907, 20297, 40013, 53597)
CASES = ("starlette", "digits", "window")
SWE = {
    "starlette": (
        "responses.py",
        "records.py",
        """Implement two functions in starlette/records.py. Use standard library urllib.parse.
def dump(values) returns a str concatenating urllib.parse.quote(value,safe="") followed by a comma per string in a single-pass iterable. Empty input gives empty text.
def load(payload) returns a list of strings by applying urllib.parse.unquote to each comma-terminated value. Empty input gives []. Reject missing final comma on nonempty input with ValueError. Preserve empty entries and literal plus.
load(dump(x)) == x for all lists of strings.
assert load("") == []
assert dump([]) == ""
""",
        """from starlette.records import dump,load
assert dump(values=iter(['a b']))=='a%20b,'
assert load(payload='x,')==['x']
""",
        """from urllib.parse import quote
values=['雪','',chr(10),'  ',chr(13),chr(34),',','+','/']
text=''.join(quote(v,safe='')+',' for v in values)
assert dump(values=iter(values))==text and load(payload=text)==values
assert load(payload='+,,')==['+','']
try: load(payload='abc')
except ValueError:pass
else:raise AssertionError
""",
    )
}
ML = {
    "digits": (
        *base.ML["digits"][:2],
        0.90,
        """Build a NumPy classifier for handwritten digits.
def transform(X, Z) returns two matrices after subtracting the mean of each row from that row and dividing by its Euclidean norm AFTER centering. Use one for zero norms. Operate on rows independently.
def predict(X, y, X_test) uses transform and selects nearest training row by maximum dot product. Return original labels, first row wins ties. Respect parameter names. Support any positive feature count.
transform(X, Z) is batch invariant.
predict(X, y, Z) is batch invariant.
predict(X, y, Z) chooses the first label when all training rows are identical.
""",
    )
}
PUBLIC = {
    "digits": """p,q=transform(X=np.array([[1.,3.],[2.,2.]]),Z=np.array([[4.,2.]]))
assert np.allclose(p,[[-1/np.sqrt(2),1/np.sqrt(2)],[0,0]]) and np.allclose(q,-p[:1])
"""
}
HIDDEN = {
    "digits": """assert list(predict(X=np.eye(3),y=np.array([-5,31,9]),X_test=np.array([[2.,2.,2.],[0.,0.,3.]])))==[-5,9]
assert np.allclose(transform(X=np.eye(2),Z=np.ones((2,2)))[1],0)
"""
}
PROOFS = {
    "window": (
        "swarm_space/Space.lean",
        "PromptSpace",
        """theorem projectGoal {V n : Nat} (p : Prompt V) (hp : p ∈ layer V (n+1)) :
    p.length = n + 1 ∧
    p ∉ layer V n ∧
    p ∈ window V (n+3) := by""",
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
