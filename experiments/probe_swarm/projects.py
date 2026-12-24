"""Public contracts and independently evaluated extensions of pinned packages."""

import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.recursive_swarm.projects import VERSIONS
from experiments.swarm_paper import projects as suite
from src.coding.swarm_evidence import lean_focus

SEEDS = (3907, 11093, 19141, 23011, 34033)
CASES = ("httpx", "penguins", "layers", "starlette", "digits", "release")
SWE = {
    "httpx": (
        "_models.py",
        "frames.py",
        """Build httpx/frames.py. Implement a small streaming text protocol for HTTPX.
def pack(items) returns a bytes frame sequence. For each string in a single-pass iterable append decimal UTF-8 byte length in ASCII then a colon then raw UTF-8 bytes. No separator.
def unpack(data) returns a list of strings from these bytes. Reject missing/empty lengths, negative lengths, non-ASCII digits, invalid UTF-8 and truncated frames with ValueError. Accept leading zeros. Empty bytes means an empty list.
unpack(pack(x)) == x for all lists of strings.
def response(items) returns httpx.Response(200,content=pack(items),headers={'Content-Type':'application/octet-stream'}).""",
        """from httpx.frames import pack,unpack,response
from httpx import Response
assert pack(iter(['ab','c']))==b'2:ab1:c'
assert unpack(b'2:ab1:c')==['ab','c']
assert isinstance(response(['a']),Response)
""",
        """assert pack(iter(['', '🐦',':']))==b'0:4:'+ '🐦'.encode()+b'1::'
assert unpack(b'01:a0:')==['a','']
for bad in (b'-1:a',b'0',b'2:x',b':',b' 1:a',b'+1:x',b'1:'+bytes([255]),b'0:2:'):
    try: unpack(bad)
    except ValueError: pass
    else: raise AssertionError('malformed frame')
r=response(iter(['a','é']))
assert r.status_code==200 and r.content==b'1:a2:'+'é'.encode() and r.headers['content-type']=='application/octet-stream'
""",
    ),
    "starlette": (
        "datastructures.py",
        "wire.py",
        """Create starlette/wire.py.
def encode(pairs) encodes a single-pass iterable of Unicode string pairs as query text using urllib.parse.urlencode with percent escapes and %20 for spaces. No leading question mark.
def decode(text) returns a list of decoded tuples in exact order. Keep blanks, duplicate keys and duplicate pairs. Use plus as literal plus, never as space. Empty string gives empty list.
decode(encode(x)) == x for all lists of string pairs.
def update(url, pairs) takes a Starlette URL. Return a new URL replacing its entire query with encode(pairs). Preserve path, authority and fragment, drop query if empty. Do not mutate inputs.""",
        """from starlette.wire import encode,decode,update
from starlette.datastructures import URL
assert encode(iter([('x','a b')]))=='x=a%20b'
assert decode('x=1&z=2')==[('x','1'),('z','2')]
assert str(update(URL('/x'),[('q','k')]))=='/x?q=k'
""",
        """assert decode('k=1&v=&k=+&k=%2B&=z')==[('k','1'),('v',''),('k','+'),('k','+'),('','z')]
assert encode(iter([('a/b',' &'),('a/b','+')]))=='a%2Fb=%20%26&a%2Fb=%2B'
url=URL('https://x.test/p?old=yes#section')
assert isinstance(update(url,[]),URL) and str(update(url,[]))=='https://x.test/p#section'
assert str(update(url,iter([('x','é')])))=='https://x.test/p?x=%C3%A9#section'
assert url.query=='old=yes'
""",
    ),
}
ML = {
    "penguins": (
        *suite.ML["penguins"][:2],
        0.88,
        """Predict penguin species. Matrices may have any positive feature count.
def transform(X, Z) returns two matrices after subtracting the training minimum per feature and dividing by training range, replacing zero ranges by one. Do not clip.
def predict(X, y, X_test) uses transform and nearest class centroid in L1 distance. Break equal distances by smallest label. Return original labels.
transform(X, Z) is batch invariant.
predict(X, y, Z) is batch invariant.
predict(X, y, Z) chooses the smallest label when all training rows are identical.
""",
    ),
    "digits": (
        *suite.ML["digits"][:2],
        0.93,
        """Classify handwritten digits. Matrices may have any positive feature count.
def transform(X, Z) returns two matrices. Subtract each row's own mean, then divide each centered row by its Euclidean norm. Constant rows map to zero.
def predict(X, y, X_test) uses transform and vectorized maximum dot product with a training row. First row wins ties. Return original labels.
transform(X, Z) is batch invariant.
predict(X, y, Z) is batch invariant.
predict(X, y, Z) chooses the first label when all training rows are identical.
""",
    ),
}
PUBLIC = {
    "penguins": """p,q=transform(np.array([[1.,2.],[3.,5.]]),np.array([[2.,3.]]))
assert np.allclose(p,[[0.,0.],[1.,1.]]) and np.allclose(q,[[.5,1/3]])
""",
    "digits": """p,q=transform(np.array([[1.,2.],[3.,5.]]),np.array([[5.,3.]]))
assert np.allclose(p,np.array([[-1.,1.],[-1.,1.]])/np.sqrt(2)) and np.allclose(q,-p[:1])
""",
}
HIDDEN = {
    "penguins": """p,q=transform(np.array([[4.,1.],[4.,5.]]),np.array([[6.,-3.]]))
assert np.allclose(p,[[0,0],[0,1]]) and np.allclose(q,[[2,-1]])
assert list(predict(np.array([[0.],[2.]]),np.array([41,-13]),np.array([[1.],[0.]])))==[-13,41]
""",
    "digits": """p,q=transform(np.full((3,4),7.),np.array([[0.,2.,0.,2.]]))
assert np.allclose(p,0) and np.allclose(q,[[-.5,.5,-.5,.5]])
assert list(predict(np.eye(3),np.array([45,-3,6]),np.ones((2,3))))==[45,45]
""",
}
PROOFS = {
    "layers": (
        "swarm_space/Space.lean",
        "PromptSpace",
        """theorem projectGoal {V n : Nat} (p : Prompt V) (hp : p ∈ layer V n) :
    p ∈ window V (n+2) ∧
    p ∉ layer V (n+1) ∧
    (window V (n+1)).length = count V n + V ^ (n+1) := by""",
    ),
    "release": (
        "delegation/Reserve.lean",
        "Delegation",
        """theorem projectGoal {cap keep : Nat} {u : Usage} (h : Reachable cap keep u)
    (room : 0 < auxiliaryLeft cap keep u) :
    Reachable cap keep ⟨u.main + min 3 keep, u.aux + 1⟩ ∧
    u.aux + keep < cap := by""",
    ),
}
split = suite.split
ORIG_TEST = suite.ML_TEST


@contextmanager
def fixtures(case, public=True):
    script = ORIG_TEST.replace(
        "from predictor import predict",
        "from predictor import predict,transform\n"
        + PUBLIC.get(case, "")
        + ("" if public else HIDDEN.get(case, "")),
    ).replace("np.array_equal(a,b)", "np.array_equal(a,b,equal_nan=True)")
    with patch.multiple(
        suite,
        SEEDS=SEEDS,
        SWE=SWE,
        ML=ML,
        PROOFS=PROOFS,
        VERSIONS=VERSIONS,
        ML_TEST=script,
        split=split,
    ):
        yield


def contract(case):
    with fixtures(case), TemporaryDirectory() as d:
        path = Path(d)
        p = suite.build(path, case)
        if case in ML:
            goal = (
                ML[case][3]
                + f" Require accuracy >= {ML[case][2]} on each of five splits. NumPy only. X and Z are float matrices, labels y are 1D arbitrary integer codes, possibly negative. Do not mutate inputs. Return a 1D integer array."
            )
            ref = PUBLIC[case]
        elif case in SWE:
            goal, ref = p.goal, SWE[case][3]
        else:
            goal = p.goal
            ref = lean_focus((path / p.reference).read_text(), goal, 2200)
        return {"goal": goal, "reference": ref, "domain": p.domain, "target": p.target}


async def grade(case, source, public=True):
    with fixtures(case, public):
        r = await suite.grade(case, source, public)
    if r["ok"]:
        return r
    text = r["output"]
    if case not in PROOFS:
        script = PUBLIC.get(case) or SWE[case][3]
        label = "integration"
        for line in script.splitlines():
            if line.startswith("assert ") and line in text:
                label = re.search(r"assert (\w+)", line)[1]
                break
        if case in ML and (label in ("np", "p") or "p,q=transform" in text):
            label = "transform"
        if case in ML and text.startswith("accuracy "):
            label = "predict"
        r["label"] = label
    return r
