"""Fresh Python transfer. Exclude Lean, whose local solver dominates the first block."""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

from experiments.methods.tasks import vector

from . import run as original

BASE = Path(__file__).parent.resolve()
ROOT = BASE / "transfer"
CASES = {
    "neighbors": vector(
        "pandas",
        "run_peaks",
        "returns the zero-based start indices of each maximal constant run whose value exceeds all its immediately neighboring values outside the run. A missing neighbor imposes no constraint. Return indices in increasing order. Linear time.",
        "assert run_peaks([1,3,3,2,4])==[1,4]",
        """import itertools
for k in range(1,8):
 for z in itertools.product([-2,0,3],repeat=k):
  v=list(z)
  ans=[]
  j=0
  for x,g in itertools.groupby(z):
   end=j+len(list(g))
   if (not j or z[j-1]<x) and (end==k or x>z[end]):ans.append(j)
   j=end
  assert run_peaks(v)==ans and tuple(v)==z
assert run_peaks([5]*80000)==[0]
""",
    ),
    "returns": vector(
        "sympy",
        "distinct_gap",
        "returns the number of ordered index pairs i < j with equal endpoint values and no occurrence of that value strictly between them, for which at least two distinct values occur strictly between i and j. Expected linear time.",
        "assert distinct_gap([4,1,1,2,4])==1",
        """import itertools
for k in range(1,9):
 for z in itertools.product([-2,0,3],repeat=k):
  v=list(z)
  ans=sum(z[i]==z[j] and z[i] not in z[i+1:j] and len(set(z[i+1:j]))>=2 for i in range(k) for j in range(i+1,k))
  assert distinct_gap(v)==ans and tuple(v)==z
assert distinct_gap(list(range(12000))*2)==12000
""",
    ),
    "distance": vector(
        "sklearn",
        "origin_distances",
        "returns a float NumPy vector containing the Euclidean distances of all points (x[i], x[0]) from the origin. Preserve relative accuracy over the finite input range when the answer is representable.",
        "assert np.allclose(origin_distances(np.array([0.,-4.])),[0.,4.])",
        """import math
for z in [np.array([.25]),np.zeros(4),np.array([1.e-210,1.e210,-3.e-210,0.]),np.array([1.e+278,-2.e+278]),np.random.default_rng(3289).normal(size=345)]:
 v=z.copy()
 y=origin_distances(v)
 assert isinstance(y,np.ndarray) and y.shape==z.shape and np.array_equal(v,z)
 np.testing.assert_allclose(y,[math.hypot(u,z[0]) for u in z],rtol=1.e-10,atol=0.)
""",
    ),
    "normalizer": vector(
        "sklearn",
        "log_partition",
        "returns a NumPy vector of the log-partition function log(3 + 2*exp(t)) at each input t. Error below 1e-10 absolute or relative for finite inputs.",
        "assert np.allclose(log_partition(np.array([0.])),[1.6094379124341003])",
        """import math
for z in [np.zeros(5),np.array([-2.e180,1024.,-777.,1.e-200,1.e210]),np.random.default_rng(2203).normal(size=231)*500]:
 v=z.copy()
 y=log_partition(v)
 assert isinstance(y,np.ndarray) and y.shape==z.shape and np.array_equal(v,z)
 for t,r in zip(z,y):
  ref=max(0.,t)+math.log(3*math.exp(-max(t,0.))+2*math.exp(min(0.,t)))
  assert math.isclose(r,ref,rel_tol=1.e-10,abs_tol=1.e-10)
""",
    ),
}
CONTROL = {
    "neighbors": """def run_peaks(x):
 a=[]
 j=0
 for i in range(len(x)):
  if i and x[i]!=x[i-1]:j=i
  if (i==len(x)-1 or x[i+1]<x[i]) and (not j or x[j-1]<x[i]):a.append(j)
 return a""",
    "returns": """def distinct_gap(x):
 last={}
 split=-1
 n=0
 for i,v in enumerate(x):
  if i>=2 and x[i-2]!=x[i-1]:split=i-2
  if v in last and last[v]<split:n+=1
  last[v]=i
 return n""",
    "distance": """import numpy as np
def origin_distances(x):
 return np.hypot(x,x[0])""",
    "normalizer": """import numpy as np
def log_partition(x):
 return np.logaddexp(np.log(3.),np.log(2.)+x)""",
}


def manifest():
    frozen = original.manifest()
    frozen["files"]["uncertainty/transfer.py"] = original.run.core.fingerprint(
        Path(__file__).read_text()
    )
    frozen["criterion"] = (
        "Four deliberately focused SWE and numerical tasks. Descriptive only. Report all attempts and paired results, no pooling or confirmatory inference. Lean absent."
    )
    return frozen


def study():
    return patch.multiple(original, ROOT=ROOT, CASES=CASES, CONTROL=CONTROL)


def audit():
    with study(), original.study(), patch.object(original.run, "manifest", manifest):

        def panel(_later, _active):
            original.run.demand(
                original.run.core.fingerprint(manifest())
                == original.run.core.fingerprint(
                    original.run.read(ROOT / "manifest.json")
                ),
                "drift",
            )
            return ROOT, CASES

        with patch.object(original.previous, "panel", panel):
            return original.previous.audit()


async def main():
    if sys.argv[1:] == ["audit"]:
        print(json.dumps(audit(), indent=2))
        return
    with study(), original.study(), patch.object(original.run, "manifest", manifest):
        if sys.argv[1:2] != ["live"]:
            await original.run.main()
            return
        original.run.demand(
            sys.argv[1:] == ["live", "--live"] and (ROOT / "manifest.json").is_file(),
            "prepare and opt in",
        )
        original.run.core.freeze(ROOT / "manifest.json", manifest())

        async def shard(i):
            p = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "experiments.uncertainty.transfer",
                str(i),
                "--live",
            )
            return await p.wait()

        codes = await asyncio.gather(*(shard(i) for i in range(original.SHARDS)))
        original.run.demand(not any(codes), str(codes))


if __name__ == "__main__":
    asyncio.run(main())
