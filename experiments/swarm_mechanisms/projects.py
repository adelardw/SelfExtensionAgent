"""New public contracts and private evaluation fixtures. Reuse the sandboxed grader."""

from contextlib import contextmanager
from unittest.mock import patch

from experiments.swarm_paper import projects as original

CASES = ("requests", "digits", "routing")
SEEDS = (9137, 12641, 23471, 31847, 62939)
SWE = {
    "requests": (
        "structures.py",
        "field_diff.py",
        """Create requests/field_diff.py with diff(before, after) and apply(before, edits).
Inputs before and after are requests.structures.CaseInsensitiveDict with str values.
diff returns a list of (name, value) edits. First list removed fields in before order
using their old spelling and None. Then in after order list new fields or fields whose
value or exact key spelling changed, using the new name and value. Compare field
identity case-insensitively as the package does. Reordering alone is not a change.
apply consumes a one-shot iterable of edits once and returns a fresh CaseInsensitiveDict.
Set values including empty strings, delete with None, ignore deletion of absent names.
An update keeps its old position with the latest spelling. A removal then addition moves
the field to the end. Neither function may mutate its inputs.""",
        """from requests.structures import CaseInsensitiveDict as Fields
from requests.field_diff import diff, apply
a=Fields([('A','1'),('b','2'),('c','3')])
b=Fields([('C','3'),('a','1'),('D','')])
assert diff(a,b)==[('b',None),('C','3'),('a','1'),('D','')]
out=apply(a,iter(diff(a,b)))
assert isinstance(out,Fields) and list(out.items())==[('a','1'),('C','3'),('D','')]
assert list(a.items())==[('A','1'),('b','2'),('c','3')]
""",
        """from itertools import permutations
original=list(a.items())
assert apply(a,()) is not a
assert diff(a,Fields(reversed(original)))==[]
edits=[('a',None),('AA',None),('B',''),('C','5'),('A','0'),('A','1')]
assert list(apply(a,iter(edits)).items())==[('B',''),('C','5'),('A','1')]
for order in permutations([('x','1'),('C','3'),('b',''),('y','')]):
    other=Fields(order)
    expected=[('A',None),*order]
    assert diff(a,other)==expected
    assert list(other.items())==list(order) and list(a.items())==original
    assert dict(apply(a,iter(expected)).items())==dict(order)
assert diff(Fields(),Fields())==[]
assert diff(a,Fields())==[('A',None),('b',None),('c',None)]
""",
    )
}
PROOFS = {
    "routing": (
        "swarm_loops/Routing.lean",
        "SwarmRouting",
        """theorem projectGoal {S A B M : Type} (u : S → A → Bool) (v : S → B → Bool)
    (send : S → M) (hu : Exact u send) (hv : Exact v send) :
    Exact (fun s (p : A × B) => u s p.1 && v s p.2) send := by""",
    )
}


@contextmanager
def fixtures():
    with patch.multiple(original, SWE=SWE, PROOFS=PROOFS, SEEDS=SEEDS):
        yield
