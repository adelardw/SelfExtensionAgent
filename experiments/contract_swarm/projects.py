"""Public multi-interface specifications. No project code runs in the host."""

import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments.recursive_swarm.projects import VERSIONS
from experiments.swarm_paper import projects as suite
from src.coding.swarm_evidence import lean_focus

SEEDS = (2017, 3041, 5219, 8069, 10037)
CASES = ("httpx", "penguins", "batch", "starlette", "digits", "window")
SWE = {
    "httpx": (
        "_models.py",
        "vary.py",
        """Build httpx/vary.py. def fields(response) reads all Vary header lines of an httpx.Response via response.headers.get_list('vary'). Split commas, strip, lowercase, discard empty, deduplicate preserving order. Return a tuple or None if '*' occurs anywhere.
def cache_key(response, request) returns None for wildcard. Otherwise return tuple of (name, tuple of all stripped request header values in order) in fields order. Use request.headers.get_list(name). Preserve value case, blanks and commas. No mutation.""",
        """from httpx.vary import fields,cache_key
from httpx import Response,Request
r=Response(200,headers=[('Vary',' A, B,a'),('vary','c, ')])
q=Request('GET','https://x.test',headers=[('a','1'),('A','2'),('B','x,y')])
assert fields(r)==('a','b','c')
assert cache_key(r,q)==(('a',('1','2')),('b',('x,y',)),('c',()))
""",
        """for value in ['A, *','*,b', '*']:
    w=Response(200,headers={'Vary':value})
    assert fields(w) is None and cache_key(w,q) is None
assert fields(Response(204))==()
assert cache_key(Response(200),q)==()
a=Response(200,headers={'Vary':'A,a, D'})
b=Request('GET','https://x.test',headers=[('D',''),('A',' Xy ')])
before=(a.headers.raw,b.headers.raw)
assert cache_key(a,b)==(('a',('Xy',)),('d',('',)))
assert before==(a.headers.raw,b.headers.raw)
""",
    ),
    "starlette": (
        "datastructures.py",
        "facets.py",
        """Create starlette/facets.py. def group(params) takes a Starlette QueryParams. Return a dict mapping each decoded key to a tuple of all decoded values, including blanks and duplicates. Preserve first key and value order. Use params.multi_items().
def retain(url, allowed) takes a Starlette URL and a single-pass iterable of decoded keys. Return a new URL with only allowed query pairs in original interleaved order. Keep duplicates, blanks, path and fragment. If no pairs remain remove the question mark. No mutation. Use urllib.parse.parse_qsl with keep_blank_values, urlencode and url.replace(query=...).""",
        """from starlette.facets import group,retain
from starlette.datastructures import QueryParams,URL
from urllib.parse import parse_qsl
u=URL('https://x.test/x?tag=1&tmp=a&mode=&tag=2#ok')
assert group(QueryParams(u.query))=={'tag':('1','2'),'tmp':('a',),'mode':('',)}
v=retain(u,iter(['mode','tag']))
assert isinstance(v,URL) and parse_qsl(v.query,keep_blank_values=True)==[('tag','1'),('mode',''),('tag','2')]
""",
        """assert str(retain(u,[]))=='https://x.test/x#ok'
assert str(u)=='https://x.test/x?tag=1&tmp=a&mode=&tag=2#ok'
z=URL('/x?a+b=x%2By&t=v&a+b=x%2By&z=#j')
w=retain(z,iter(['a b','z','a b']))
assert w.path=='/x' and w.fragment=='j'
assert parse_qsl(w.query,keep_blank_values=True)==[('a b','x+y'),('a b','x+y'),('z','')]
assert list(group(QueryParams(z.query)).items())==[('a b',('x+y','x+y')),('t',('v',)),('z',('',))]
""",
    ),
}
ML = {
    "penguins": (
        *suite.ML["penguins"][:2],
        0.88,
        """Classify penguin species from four measurements plus a constant. Missing entries are NaN.
def transform(X, Z) returns two matrices imputed with training column medians (all missing uses zero), then centered and scaled with imputed training mean and population std (zero std uses 1).
def predict(X, y, X_test) uses transform and nearest class centroid by squared Euclidean distance. Return original integer labels. Smallest label breaks ties.""",
    ),
    "digits": (
        *suite.ML["digits"][:2],
        0.94,
        """Classify handwritten digits from 64 pixels with varying brightness.
def transform(X, Z) returns two matrices, each row divided by its own Euclidean norm. Zero rows remain zero.
def predict(X, y, X_test) uses transform and vectorized one nearest neighbor by squared Euclidean distance. First index wins ties. Return original integer labels.""",
    ),
}
PROOFS = {
    "batch": (
        "swarm_feedback/Serial.lean",
        "Serial",
        """theorem projectGoal {J R : Type} (api : J → R) (xs ys : List J) (seen : List R) :
    (queue api (xs ++ ys) seen).length = seen.length + xs.length + ys.length ∧
    queue api (xs ++ ys) [] = queue api xs [] ++ queue api ys [] := by""",
    ),
    "window": (
        "delegation/Reserve.lean",
        "Delegation",
        """theorem projectGoal {cap keep : Nat} {u : Usage} (h : Reachable cap keep u)
    (room : 0 < auxiliaryLeft cap keep u) :
    Reachable cap keep ⟨u.main, u.aux + 1⟩ ∧
    u.main + u.aux + min 3 keep < cap := by""",
    ),
}
ORIGINAL = suite.split


def split(root, case, seed):
    y = ORIGINAL(root, case, seed)
    rng = np.random.default_rng(seed + 71)
    with np.load(root / "features.npz") as f:
        data = dict(f)
    for k in ("X", "X_test"):
        x = data[k]
        if case == "digits":
            x = x * rng.uniform(0.3, 1.8, (len(x), 1))
        else:
            x[rng.random(x.shape) < 0.035] = np.nan
            x = np.column_stack([x, np.ones(len(x))])
        data[k] = x
    np.savez(root / "features.npz", **data)
    return y


PUBLIC = {
    "digits": """a=np.array([[3.,4.],[0.,0.]])
b=np.array([[0.,2.]])
p,q=transform(a,b)
assert np.allclose(p,[[.6,.8],[0,0]]) and np.allclose(q,[[0,1]])
""",
    "penguins": """a=np.array([[1.,2.],[3.,np.nan],[5.,2.]])
b=np.array([[np.nan,3.]])
p,q=transform(a,b)
assert np.allclose(p[:,0],[-np.sqrt(1.5),0,np.sqrt(1.5)]) and np.allclose(q,[[0.,1.]])
""",
}
HIDDEN = {
    "digits": """p,q=transform(np.eye(3),np.zeros((2,3)))
assert np.allclose(p,np.eye(3)) and np.allclose(q,0)
assert list(predict(np.eye(2),np.array([72,-9]),np.array([[1.,1.]])))==[72]
""",
    "penguins": """p,q=transform(np.array([[np.nan,1.],[np.nan,3.]]),np.array([[np.nan,4.]]))
assert np.allclose(p,[[0,-1],[0,1]]) and np.allclose(q,[[0,2]])
assert list(predict(np.eye(2),np.array([72,-9]),np.array([[1.,1.]])))==[-9]
""",
}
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
        return dict(goal=goal, reference=ref, domain=p.domain, target=p.target)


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
