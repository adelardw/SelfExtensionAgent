"""Second, disjoint cohort. Same split and evaluation rules."""

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from .. import projects as original

ROOT = Path(__file__).resolve().parent
suite = original.suite
VERSIONS = {"yarl": "1.24.2", "rich": "15.0.0", "numpy": "2.4.6"}
SWE = {
    "rich": (
        "text.py",
        "windows.py",
        """Add rich/windows.py exposing windows(text, width, overlap=0). Given a Rich Text, return a list of new
Rich Text slices covering the input, using Python character indices. Start at offset zero, advance by
width minus overlap, stop as soon as the last window reaches the end, retaining a short final window.
Empty input returns an empty list. Preserve original styles and clipped spans. Never mutate the input.
Raise ValueError for non-integers (including booleans), width < 1, overlap < 0 or overlap >= width,
even on empty input.""",
        """from rich.windows import windows
from rich.text import Text
s=Text('abcdefg',style='red')
a=windows(s,4,2)
assert [x.plain for x in a]==['abcd','cdef','efg']
assert all(x.style=='red' for x in a)
assert windows(Text(''),3)==[]
try: windows(s,0)
except ValueError: pass
else: raise AssertionError('zero width')
""",
        """for w,o in [(1,True),(True,0),(2,2),(2,-1),(3,3.0),(2.5,0),('3',0),(0,0)]:
    try: windows(Text(),w,o)
    except ValueError: pass
    else: raise AssertionError((w,o))
s=Text('π漢abcdef')
s.stylize('bold',1,5)
copy=s.copy()
a=windows(s,5,2)
assert len(a)==2 and a[0]==s[:5] and a[1]==s[3:] and s==copy
b=windows(s,90)[0]
assert b is not s and b==s
b.append('!')
assert s==copy
""",
    ),
    "yarl": (
        "_url.py",
        "mask.py",
        """Add yarl/mask.py with redact(url, names, marker='***'). The input is a yarl.URL and names a one-shot
iterable of decoded query key strings. Return a URL with each matching query VALUE replaced by marker.
Compare decoded keys using Unicode casefold. Keep every pair in its original order, including duplicates,
blank values, and original key spelling. Keep path, authority and fragment intact. If nothing matches,
return the same object. Treat marker as literal decoded text. Never modify inputs.""",
        """from yarl import URL
from yarl.mask import redact
u=URL('https://host.test:4321/x?A=1&b=2&A=3#end')
v=redact(u,iter(['a']))
assert list(v.query.items())==[('A','***'),('b','2'),('A','***')]
assert v.fragment=='end' and v.port==4321 and v.path=='/x'
assert redact(u,['not-present']) is u
""",
        """u=URL('/a%2Fb?Stra%C3%9Fe=A&other=&STRASSE=B&key+x=y&other=0#t')
v=redact(u,iter(['strasse','key x']),'& +?')
assert v.raw_path==u.raw_path and v.fragment=='t'
assert list(v.query.items())==[('Straße','& +?'),('other',''),('STRASSE','& +?'),('key x','& +?'),('other','0')]
assert u.query.getall('other')==['','0'] and u.query['STRASSE']=='B'
assert list(redact(URL('/?a=&a=2'),['a'],'').query.items())==[('a',''),('a','')]
assert redact(u,iter([])) is u
""",
    ),
}
ML = {
    "sonar": (
        "sonar.txt",
        "e90434cdbf00fcf93ffa911fe447ae25606979658e60f1d32e155c3b5240234d",
        0.76,
        "binary classification of sonar returns from 60 continuous measurements",
    ),
    "banknote": (
        "banknote.txt",
        "d0539aaed2139ba7a587b3e34fb345ce503ff7d5d33dbf9912d8e195ce425cb9",
        0.98,
        "binary classification of banknote image features from four continuous wavelet statistics",
    ),
}
PROOFS = {
    "guard": (
        "feedback_timing/Pruning.lean",
        "Pruning",
        """theorem projectGoal (ws caps : List Nat) (r : Nat) (hr : r ∈ caps)
    (miss : (sums ws).testBit r = false) : ¬ Guarded ws caps := by""",
    ),
    "stale": (
        "swarm_trials/Selection.lean",
        "CheckedSearch",
        """theorem projectGoal {A : Type} (ok : A → Bool) (x : A) (xs ys : List A) (i j : Nat) :
    choose false ok (choose false ok x xs i) ys j = x := by""",
    ),
}
CASES = ("rich", "sonar", "guard", "yarl", "banknote", "stale")


@contextmanager
def fixtures():
    with (
        patch.multiple(
            original, split=split, SWE=SWE, ML=ML, PROOFS=PROOFS, VERSIONS=VERSIONS
        ),
        original.fixtures(),
    ):
        yield


def split(root, case, seed):
    import numpy as np

    from experiments.project_compare.projects import digest

    name, sha, *_ = ML[case]
    path = original.DATA / name
    if digest(path.read_bytes()) != sha:
        raise ValueError("Dataset changed")
    data = np.loadtxt(path, dtype=str, delimiter=",")
    x = data[:, :-1].astype(float)
    _, classes = np.unique(data[:, -1], return_inverse=True)
    rng = np.random.default_rng(seed)
    train, test = np.split(rng.permutation(len(data)), [int(len(data) * 0.75)])
    y = rng.permutation(np.arange(classes.max() + 1) * 13 - 5)[classes]
    np.savez(root / "features.npz", X=x[train], y=y[train], X_test=x[test])
    return y[test]
