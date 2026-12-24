"""Only registered public checks and task descriptions enter each new workspace."""

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.project_compare.projects import digest
from experiments.swarm_paper import projects as suite

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "tmp/swarm_utility"
VERSIONS = {"urllib3": "2.6.3", "h11": "0.16.0", "numpy": "2.4.6"}
SWE = {
    "urllib3": (
        "_collections.py",
        "vary_keys.py",
        """Add urllib3/vary_keys.py exposing vary_key(request, response). Both inputs are HTTPHeaderDict.
Read all Vary header lines from response. Split on commas, strip spaces and tabs, ignore empty names,
lowercase and deduplicate, then sort. A field '*' anywhere returns None (not cacheable).
Otherwise return a tuple of (lowercase_name, tuple_of_values) for these names from request.
Preserve repeated values in input order. Strip only spaces/tabs around each value, do not split
request values. Use an empty tuple for a missing header. Do not mutate inputs.""",
        """from urllib3._collections import HTTPHeaderDict as H
from urllib3.vary_keys import vary_key
a=H([('Accept','x, y'),('accept',' z '),('B','d')])
b=H([('Vary',' B, ACCEPT'),('vary','Accept, C')])
assert vary_key(a,b)==(('accept',('x, y','z')),('b',('d',)),('c',()))
assert vary_key(a,H())==()
assert vary_key(a,H({'vary':'*'})) is None
""",
        """c=H([('x',''),('X',' a'),('x','b'),('Y','  one, two  ')])
v=H([('vary','y, , x'),('VARY','X,, missing')])
before=list(c.items()),list(v.items())
assert vary_key(c,v)==(('missing',()),('x',('','a','b')),('y',('one, two',)))
assert before==(list(c.items()),list(v.items()))
assert vary_key(c,H([('vary','X'),('Vary',' Y, *, Z')])) is None
assert vary_key(c,H({'vary':' ,  , '}))==()
""",
    ),
    "h11": (
        "_events.py",
        "collect.py",
        """Add h11/collect.py with collect(events, limit). Consume an iterator of already parsed h11
events for one response, skipping any leading InformationalResponse events. Require one Response
then zero or more Data then EndOfMessage. Return (status_code, bytes_body, list_of_raw_trailer_pairs).
Preserve original trailer header spelling, duplicates and order using raw_items(). Stop exactly at
EndOfMessage. Raise ValueError on unexpected order, premature exhaustion, negative limit, or
if the sum of data byte lengths exceeds limit. Stop immediately on overflow. No Content-Length checks.""",
        """import h11
from h11.collect import collect
r=h11.Response(status_code=200,headers=[])
i=h11.InformationalResponse(status_code=103,headers=[])
d=h11.Data(data=b'ab')
e=h11.EndOfMessage(headers=[(b'X-Key', b'z')])
xs=iter([i,r,d,e,r])
assert collect(xs,2)==(200,b'ab',[(b'X-Key',b'z')])
assert next(xs) is r
def invalid(seq,n=10):
    try: collect(iter(seq),n)
    except ValueError: return
    raise AssertionError('Expected ValueError')
invalid([r,d,e],1)
invalid([r,d])
""",
        """for seq in ([],[i],[e],[d,r,e],[r,r,e],[r,i,e],[r,h11.ConnectionClosed()]):
    invalid(seq)
invalid([r,e],-1)
assert collect(iter([i,i,r,h11.EndOfMessage()]),0)==(200,b'',[])
tr=[(b'X',b'1'),(b'x',b'2')]
out=collect(iter([r,h11.Data(data=bytearray(b'abc')),d,h11.EndOfMessage(headers=tr)]),5)
assert out==(200,b'abcab',tr) and type(out[1]) is bytes
xs=iter([r,d,d,e])
invalid(xs,3)
assert next(xs) is e
""",
    ),
}
ML = {
    "seeds": (
        "seeds.txt",
        "1f3f83c0d8485ae9148061389d19628607e3f5660e3d6f40ec9102fb398bb12f",
        0.88,
        "classification of three wheat varieties from seven geometric properties in different units",
    ),
    "ionosphere": (
        "ionosphere.txt",
        "46d52186b84e20be52918adb93e8fb9926b34795ff7504c24350ae0616a04bbd",
        0.89,
        "binary classification of radar returns from 34 real features including a constant column",
    ),
}
PROOFS = {
    "queue": (
        "swarm_feedback/Serial.lean",
        "Serial",
        """theorem projectGoal {J R : Type} (api : J → R) (xs ys : List J) (seen : List R) :
    queue api (xs ++ ys) seen = queue api xs seen ++ queue api ys [] := by""",
    ),
    "prefix": (
        "swarm_space/Space.lean",
        "PromptSpace",
        """theorem projectGoal {V n m : Nat} (p q : Prompt V)
    (hp : p ∈ window V n) (hq : q ∈ layer V m) :
    p ++ q ∈ window V (n + m) ∧ (p ++ q).length ≥ m := by""",
    ),
}
CASES = ("urllib3", "seeds", "queue", "h11", "ionosphere", "prefix")
SEEDS = (13, 61, 93, 177, 229)


def split(root, case, seed):
    filename, sha, *_ = ML[case]
    path = DATA / filename
    if digest(path.read_bytes()) != sha:
        raise ValueError("Dataset changed")
    data = np.loadtxt(path, dtype=str, delimiter="," if case == "ionosphere" else None)
    x = data[:, :-1].astype(float)
    _, classes = np.unique(data[:, -1], return_inverse=True)
    rng = np.random.default_rng(seed)
    train, test = np.split(rng.permutation(len(data)), [int(len(data) * 0.75)])
    y = rng.permutation(np.arange(classes.max() + 1) * 13 - 5)[classes]
    np.savez(root / "features.npz", X=x[train], y=y[train], X_test=x[test])
    return y[test]


@contextmanager
def fixtures():
    with patch.multiple(
        suite,
        SWE=SWE,
        PROOFS=PROOFS,
        ML=ML,
        split=split,
        SEEDS=SEEDS,
        VERSIONS=VERSIONS,
    ):
        yield
