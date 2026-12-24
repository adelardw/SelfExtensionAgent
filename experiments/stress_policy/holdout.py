"""Fresh tasks after the two initial panels. Independent grading only after all assignments."""

import asyncio
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from experiments.collective_runtime import audit as previous
from experiments.collective_runtime import controls
from experiments.field_trial.tasks import Case
from experiments.methods.tasks import theorem, vector

from .run import BASE, original, run, settings

ROOT = BASE / "holdout"
CASES = {
    "zeroes": vector(
        "pandas",
        "zero_windows",
        "returns the number of nonempty contiguous subarrays whose sum is zero, counted by position. Expected linear time.",
        "assert zero_windows([1,-1,0])==3",
        """import itertools
for k in range(1,8):
 for row in itertools.product([-2,0,1],repeat=k):
  v=list(row)
  assert zero_windows(v)==sum(sum(row[i:j])==0 for i in range(k) for j in range(i+1,k+1))
  assert tuple(v)==row
assert zero_windows([0]*50000)==1250025000
assert zero_windows([10**40,1,-10**40])==0
""",
    ),
    "skyline": Case(
        "sympy",
        "swe",
        "sympy/utilities/skyline_area.py",
        "sympy/utilities/iterables.py",
        "def skyline_area(heights: list[int]) -> int\nCompute the maximum area of an axis-aligned rectangle under adjacent bars of width 1 and nonnegative integer heights. Empty input gives 0. Linear time.",
        "from solution import skyline_area\nassert skyline_area([2,1,5,6,2,3])==10\n",
        """import itertools
for n in range(8):
 for a in itertools.product([0,2,5], repeat=n):
  b=list(a)
  assert skyline_area(b)==max((min(a[i:j])*(j-i) for i in range(n) for j in range(i+1,n+1)),default=0)
  assert tuple(b)==a
assert skyline_area(list(range(1,40001)))==20000*20001
""",
    ),
    "robust": vector(
        "sklearn",
        "robust_loss",
        "returns a float NumPy vector containing sqrt(1+t*t) minus one for each t in x. Keep relative accuracy for both tiny and huge inputs.",
        "assert np.allclose(robust_loss(np.array([0.,-3.])),[0.,np.sqrt(10.)-1])",
        """import math
rng=np.random.default_rng(501)
for a in (rng.normal(size=89),np.array([1.e-120,-1.e-7,1.e-10,-1.e250,1.e160,0.]),np.zeros(1)):
 b=a.copy()
 want=[abs(t)*(abs(t)/(math.hypot(1.,t)+1.)) for t in a]
 got=robust_loss(b)
 assert np.array_equal(a,b) and isinstance(got,np.ndarray) and got.shape==a.shape
 np.testing.assert_allclose(got,want,rtol=1.e-8,atol=0.)
""",
    ),
    "quadratic": vector(
        "sklearn",
        "quadratic_mean",
        "returns a float scalar, the root mean square of x. Avoid overflow and underflow even if a direct square is not representable.",
        "assert np.isclose(quadratic_mean(np.array([3.,4.])),np.sqrt(12.5))",
        """import math
rng=np.random.default_rng(402)
for a in (rng.normal(size=77),np.array([2.e-200,-3.e-200]),np.array([1.e250,-1.e250,0.]),np.zeros(2),np.array([-2.])):
 b=a.copy()
 actual=quadratic_mean(b)
 assert np.array_equal(a,b) and np.isscalar(actual)
 assert math.isclose(actual,math.hypot(*a)/math.sqrt(a.size),rel_tol=1.e-9,abs_tol=0.)
""",
    ),
    "rotate": theorem(
        "(xs : List Nat) (k a : Nat) : ((xs.drop k) ++ (xs.take k)).count a = xs.count a"
    ),
    "expand": theorem("(n : Nat) : n * n + 2 * n + 1 = (n + 1) * (n + 1)"),
}
CONTROL = {
    "zeroes": """def zero_windows(x):
 seen={0:1}
 s=ans=0
 for v in x:
  s+=v
  ans+=seen.get(s,0)
  seen[s]=seen.get(s,0)+1
 return ans""",
    "skyline": """def skyline_area(heights):
 s=[]
 best=0
 for i,v in enumerate(heights+[0]):
  start=i
  while s and s[-1][1]>v:
   start,h=s.pop()
   best=max(best,(i-start)*h)
  s.append((start,v))
 return best""",
    "robust": """import numpy as np
def robust_loss(x):
 y=np.abs(x)
 return y*(y/(np.hypot(1,y)+1))""",
    "quadratic": """import numpy as np
def quadratic_mean(x):
 m=max(abs(x))
 return m*np.sqrt(np.mean((x/(m or 1))**2))""",
    "rotate": "  rw [List.count_append, Nat.add_comm, ← List.count_append, List.take_append_drop]",
    "expand": "  simp only [Nat.add_mul, Nat.mul_add, Nat.one_mul, Nat.mul_one]\n  omega",
}


def manifest():
    frozen = original()
    for path in (Path(__file__), BASE / "run.py"):
        frozen["files"][str(path.relative_to(BASE.parent))] = run.core.fingerprint(
            path.read_text()
        )
    frozen["tasks"] = {key: run.core.fingerprint(vars(c)) for key, c in CASES.items()}
    frozen["contrast"] = (
        "Post-refinement replication. Same arms and criterion. No pooling with previous experiments or retries."
    )
    return frozen


@contextmanager
def study():
    with (
        patch.object(run, "ROOT", ROOT),
        patch.object(run, "CASES", CASES),
        patch.object(controls, "CONTROL", CONTROL),
        patch.object(run, "settings", settings),
        patch.object(run, "manifest", manifest),
    ):
        yield


def audit():
    def panel(_later, _active):
        run.demand(
            run.core.fingerprint(manifest())
            == run.core.fingerprint(run.read(ROOT / "manifest.json")),
            "holdout drift",
        )
        return ROOT, CASES

    with study(), patch.object(previous, "panel", panel):
        return previous.audit()


async def main():
    if sys.argv[1:] == ["audit"]:
        print(json.dumps(audit(), indent=2))
        return
    with study():
        if sys.argv[1:2] != ["live"]:
            await run.main()
            return
        run.demand(sys.argv[1:] == ["live", "--live"], "explicit live gate required")
        run.demand((ROOT / "manifest.json").is_file(), "prepare first")
        run.core.freeze(ROOT / "manifest.json", manifest())

        async def shard(i):
            p = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "experiments.stress_policy.holdout",
                str(i),
                "--live",
            )
            return await p.wait()

        codes = await asyncio.gather(*(shard(i) for i in range(run.SHARDS)))
        run.demand(not any(codes), str(codes))


if __name__ == "__main__":
    asyncio.run(main())
