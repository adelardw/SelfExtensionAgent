"""Fresh tasks with project dependencies available to candidate probes."""

import asyncio
from pathlib import Path
from unittest.mock import patch

from experiments.field_trial.checks import copy_deps
from experiments.field_trial.tasks import Case

from . import run as pilot

ROOT = Path(__file__).parent / "validation"
CASES = {
    "intervals": Case(
        "pandas",
        "swe",
        "pandas/core/integer_intervals.py",
        "pandas/core/algorithms.py",
        """Build a lossless adapter for inclusive integer ranges. Do not enumerate gaps. Values may be negative or arbitrary precision.
def compress(x) reads a possibly unsorted, single-pass iterable of integers. Return a sorted list of disjoint inclusive (start, end) tuples representing the set of inputs. Merge adjacent values into maximal ranges.
def merge(left, right) returns the same canonical representation for the union of two iterables of inclusive intervals. Inputs may be unsorted, overlapping or contain duplicates. Raise ValueError on start > end. Both functions must run in O(n log n) in the number of input items, independent of the width of the ranges.""",
        """from solution import compress,merge
assert compress([3,5,4,3,9])==[(3,5),(9,9)]
assert merge([(0,2)],[(3,5)])==[(0,5)]
""",
        """import random
rng=random.Random(236)
for i in range(120):
 xs=[rng.randrange(-40,40) for _ in range(i)]
 oracle=[]
 for v in sorted(set(xs)):
  if oracle and oracle[-1][1]+1==v:oracle[-1]=(oracle[-1][0],v)
  else:oracle.append((v,v))
 assert compress(iter(xs))==oracle
 assert merge(iter(compress(xs[1::2])[::-1]),iter(compress(xs[::2])))==oracle
assert merge([(-8000,4000),(7,8)],[(5,9000),(0,9)])==[(-8000,9000)]
assert compress([2**60+1,2**60])==[(2**60,2**60+1)]
try:merge([],[(3,1)])
except ValueError:pass
else:raise AssertionError
""",
    ),
    "midrank": Case(
        "sklearn",
        "ml",
        "sklearn/preprocessing/midrank.py",
        "sklearn/preprocessing/_discretization.py",
        """Implement an empirical mid-distribution transform for float matrices with NaNs. Do not interpolate between training values.
def transform(X, Z) returns just the transformed query matrix as float ndarray, same shape as Z. In each column use only non-NaN training values. For each query value output (number strictly smaller + half the number equal) divided by the number of valid training values. If the training column is all missing, return 0.5 for nonmissing queries. Preserve query NaNs. Accept empty query batches. No quadratic comparison arrays.
transform(X, Z) is batch invariant.""",
        """from solution import transform
import numpy as np
x=np.array([[1.,2.],[1.,4.],[3.,6.]])
np.testing.assert_allclose(transform(x,np.array([[1.,5.],[4.,6.]])),[[1/3,2/3],[1,5/6]])
""",
        """g=np.random.default_rng(998)
for n in (1,5,29):
 x=g.integers(-3,4,(n,5)).astype(float);x[:,0]=np.nan;x[::3,1]=np.nan
 z=g.integers(-5,6,(9,5)).astype(float);z[1:3,:]=np.nan
 orig=x.copy(),z.copy()
 want=z.copy()
 for (i,j),v in np.ndenumerate(z):
  a=x[:,j];a=a[~np.isnan(a)]
  if not np.isnan(v):want[i,j]=np.mean((np.sign(v-a)+1)/2) if len(a) else .5
 out=transform(x,z)
 assert isinstance(out,np.ndarray) and out.dtype.kind=='f'
 np.testing.assert_allclose(out,want,equal_nan=True)
 assert transform(x,z[:0]).shape==(0,5)
 for v,w in zip(orig,(x,z)):np.testing.assert_array_equal(v,w)
""",
    ),
    "duplication": Case(
        "lean",
        "lean",
        "Duplicate.txt",
        "src/Init/Data/List/Count.lean",
        """theorem projectGoal (xs ys : List Nat) (k : Nat) :
    (xs ++ ys ++ xs).count k = 2 * xs.count k + ys.count k := by""",
        "",
        "",
    ),
}
CONTROL = {
    "intervals": """def merge(left,right):
 out=[]
 for a,b in sorted([*left,*right]):
  if a>b:raise ValueError()
  if out and out[-1][1]>=a-1:out[-1]=(out[-1][0],max(out[-1][1],b))
  else:out.append((a,b))
 return out
def compress(x):return merge(((a,a) for a in x),[])
""",
    "midrank": """import numpy as np
def transform(X,Z):
 r=Z.astype(float).copy()
 for j,v in enumerate(X.T):
  a=np.sort(v[~np.isnan(v)])
  q=Z[:,j]
  r[:,j]=np.where(np.isnan(q),np.nan,(np.searchsorted(a,q)+np.searchsorted(a,q,'right'))/(2*len(a)) if len(a) else .5)
 return r
""",
    "duplication": "  simp only [List.count_append]\n  omega",
}


class ProjectLab(pilot.Lab):
    def prepare_probe_dependencies(self, root):
        if self.project.domain == "ml":
            copy_deps(root)


base = pilot.run.manifest


def protocol():
    spec = base()
    spec["scripts"]["validation"] = pilot.core.fingerprint(Path(__file__).read_text())
    spec["criterion"] = "Final descriptive validation. No pooling with earlier panels."
    return spec


async def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "score", *map(str, range(9))])
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    with (
        patch.object(pilot, "CASES", CASES),
        patch.object(pilot, "Lab", ProjectLab),
        patch.dict(pilot.run.CASES, CASES, clear=True),
        patch.object(pilot.controls, "CONTROL", CONTROL),
        patch.object(pilot.run, "RESULTS", ROOT / "runs"),
        patch.object(pilot.analysis, "ROOT", ROOT),
        patch.object(pilot.run, "settings", pilot.settings),
    ):
        if args.action == "prepare":
            (ROOT / "runs").mkdir(parents=True, exist_ok=True)
            for name in {c.repo for c in CASES.values()}:
                print(name, pilot.sources.prepare(name))
            await pilot.controls.check()
        elif not (ROOT / "manifest.json").exists():
            parser.error("prepare first")
        spec = protocol()
        for module in (pilot, pilot.analysis):
            spec["scripts"]["pilot_" + Path(module.__file__).stem] = (
                pilot.core.fingerprint(Path(module.__file__).read_text())
            )
        pilot.core.freeze(ROOT / "manifest.json", spec)
        if args.action == "score":
            with patch.object(pilot.analysis, "manifest", lambda: spec):
                await pilot.analysis.main()
        elif args.action != "prepare":
            if not args.live:
                parser.error("--live required")
            i, j = divmod(int(args.action), 3)
            for job in list(pilot.run.jobs(i))[3 * j : 3 * j + 3]:
                await pilot.trial(*job)


if __name__ == "__main__":
    asyncio.run(main())
