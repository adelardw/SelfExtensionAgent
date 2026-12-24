"""New project extensions. No generated code is imported in the host."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from experiments.swarm_paper import projects as suite

CASES = ("httpx", "digits", "cover", "starlette", "mpg", "prefixes")
VERSIONS = {"starlette": "1.2.1", "httpx": "0.28.1", "numpy": "2.4.6"}
SEEDS = (1831, 3967, 5407, 7877, 9539)
SWE = {
    "httpx": (
        "_models.py",
        "retry_plan.py",
        """Create httpx/retry_plan.py defining schedule(responses, now, cap, total).
Consume a single-pass iterable of httpx.Response. Return a list of integer delays for consecutive 429 or 503 responses only.
Stop on and consume the first other response, or the first invalid Retry-After or delay that would exceed total. Never read beyond it.
Require exactly one Retry-After header line (case insensitive). Strip whitespace. Accept ASCII unsigned decimal seconds or a timezone-aware HTTP date, subtract aware datetime now, ceil positive fractions, floor negatives to zero. A date contains a comma, do not split values. Clamp each wait to nonnegative integer cap before accounting. total is a nonnegative integer. Include zero waits even after exact exhaustion. Never mutate responses.""",
        """from httpx.retry_plan import schedule
from httpx import Response
from datetime import datetime,timezone
t=datetime(2024,1,1,0,0,0,500000,tzinfo=timezone.utc)
def r(x,status=429):
    return Response(status,headers=[('retry-after',v) for v in x] if isinstance(x,list) else {'Retry-After':x})
a=iter([r('2'),r('Mon, 01 Jan 2024 00:00:04 GMT',503),r('8'),r('0'),r('3'),r('1')])
assert schedule(a,t,4,10)==[2,4,4,0]
assert next(a).headers['Retry-After']=='1'
assert schedule(iter([r(['2','3'])]),t,4,10)==[]
""",
        """for bad in ['+2','-1','1_0','2.1','1, 2','Mon, 01 Jan 2024 00:00:01','']:
    assert schedule(iter([r(bad)]),t,5,11)==[]
for stop in [r('1',200),Response(503),r(['1','1'])]:
    it=iter([r(' 003 '),stop,r('9')])
    assert schedule(it,t,2,9)==[2] and next(it).headers['retry-after']=='9'
a=r('Sun, 31 Dec 2023 23:59:59 GMT')
before=list(a.headers.raw)
assert schedule(iter([a,r('12')]),t,0,0)==[0,0] and list(a.headers.raw)==before
""",
    ),
    "starlette": (
        "datastructures.py",
        "overlay.py",
        """Create starlette/overlay.py defining overlay(url, changes). Input starlette.datastructures.URL and a one-pass iterable of (key, values) with string keys, values None or one-pass iterable of strings.
Replace all query pairs for a changed key at its first original position. None or empty removes it. Last update wins including deletion. New keys appear at the end in first-update order, even after re-add. Preserve untouched duplicate pairs and their interleaving, blanks, fragment and the rest of the URL. Return a new URL. Never modify inputs. Preserve decoded semantics with correct query escaping.""",
        """from starlette.overlay import overlay
from starlette.datastructures import URL
from urllib.parse import parse_qsl
def pairs(u): return parse_qsl(u.query,keep_blank_values=True)
u=URL('https://x.test/r?a=1&b=2&a=3&c=4#F')
v=overlay(u,iter([('a',iter(['x',''])),('b',None),('d',['a+b'])]))
assert isinstance(v,URL) and pairs(v)==[('a','x'),('a',''),('c','4'),('d','a+b')]
assert str(u)=='https://x.test/r?a=1&b=2&a=3&c=4#F'
""",
        """w=URL('/x?a=1&b=&a=2&d=3&b=z#f')
v=overlay(w,iter([('z',None),('y',['a b']),('z',['+']),('d',[]),('b',None),('b',iter(['&']))]))
assert pairs(v)==[('a','1'),('b','&'),('a','2'),('z','+'),('y','a b')]
assert v.fragment=='f' and v.path=='/x'
assert str(overlay(URL('/z?x=3#k'),[('x',[])]))=='/z#k'
assert pairs(overlay(w,[]))==pairs(w)
""",
    ),
}
ML = {
    "digits": (
        *suite.ML["digits"][:2],
        0.94,
        "handwritten digits with 64 pixel features plus 8 independent noise columns and two constant columns. Pixel columns share a scale, noise columns have high variance. Normalize appropriately",
    ),
    "mpg": (
        *suite.ML["mpg"][:2],
        3.1,
        "fuel economy regression on six continuous features in different units with an added constant column and a redundant copy of the first column. Use a nonlinear method or feature expansion",
    ),
}
PROOFS = {
    "cover": (
        "certified_portfolio/Portfolio.lean",
        "Portfolio",
        """theorem projectGoal {α : Type} (ok shape : α → Bool) (n : Nat) (old xs ys : List α)
    (necessary : ∀ a, ok a = true → shape a = true)
    (ha : xs.any ok = true) (h : (run ok n xs).isSome = true) :
    ∃ a ∈ (weave (protect shape old xs) ys).take (2*n), ok a = true := by""",
    ),
    "prefixes": (
        "swarm_space/Space.lean",
        "PromptSpace",
        """theorem projectGoal {V m n : Nat} (p q : Prompt V)
    (hp : p ∈ layer V m) (hq : q ∈ window V n) :
    [p ++ q, q] ∈ tuples [m+n,n] V ∧ (p ++ q).length ≥ m := by""",
    ),
}
original_split = suite.split


def split(root, case, seed):
    labels = original_split(root, case, seed)
    rng = np.random.default_rng(seed + 222)
    with np.load(root / "features.npz") as f:
        arrays = {k: f[k] for k in f.files}
    for key in ["X", "X_test"]:
        x = arrays[key]
        extra = rng.normal(size=(len(x), 8)) * 100 if case == "digits" else x[:, :1]
        arrays[key] = np.column_stack(
            [x, extra, np.ones((len(x), 2 if case == "digits" else 1))]
        )
    np.savez(root / "features.npz", **arrays)
    return labels


@contextmanager
def fixtures():
    with patch.multiple(
        suite,
        SWE=SWE,
        ML=ML,
        PROOFS=PROOFS,
        SEEDS=SEEDS,
        split=split,
        VERSIONS=VERSIONS,
    ):
        yield
