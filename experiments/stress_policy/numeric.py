"""Focused post-review numerical pilot. Four arms and no retries."""

import asyncio
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from experiments.collective_runtime import audit as previous
from experiments.collective_runtime import controls
from experiments.methods.tasks import vector

from .run import BASE, original, run, settings

ROOT = BASE / "numeric"
SHARDS = 4
CASES = {
    "cauchy": vector(
        "sklearn",
        "cauchy_penalty",
        "returns a float NumPy vector containing the Cauchy penalty log(1+t*t) for every t in x. Keep relative accuracy for tiny and huge inputs.",
        "assert np.allclose(cauchy_penalty(np.array([1.,0.,-2.])),[np.log(2.),0.,np.log(5.)])",
        """import math
for v in [np.random.default_rng(815).normal(size=77),np.array([1.e-130,-1.e-11,-2.e-8,1.e210,-6.e299]),np.zeros(1)]:
 z=v.copy()
 actual=cauchy_penalty(z)
 assert np.array_equal(v,z) and isinstance(actual,np.ndarray) and actual.shape==z.shape
 np.testing.assert_allclose(actual,[math.log1p(t*t) if abs(t)<1.e100 else 2*math.log(abs(t)) for t in v],rtol=1.e-9,atol=0.)
""",
    ),
    "participation": vector(
        "sklearn",
        "participation_ratio",
        "returns the scalar effective number of active coordinates (sum of squares of x) squared divided by the sum of fourth powers of x. Return 0 for an all-zero vector. Keep relative accuracy at all magnitudes.",
        "assert np.isclose(participation_ratio(np.array([-2.,0.,2.])),2.)",
        """import math
for v in [np.random.default_rng(811).normal(size=84),np.array([1.e-150,-2.e-150]),np.array([3.e244,3.e244,1.e244,0.]),np.zeros(4),np.array([-.7])]:
 z=v.copy()
 actual=participation_ratio(z)
 assert np.isscalar(actual) and np.array_equal(z,v)
 s=math.hypot(*v)
 expected=1/math.fsum((t/s)**4 for t in v) if s else 0
 assert math.isclose(actual,expected,rel_tol=1.e-9)
""",
    ),
    "smooth": vector(
        "sklearn",
        "smoothed_sign",
        "returns a float NumPy vector. For each value t in x compute t divided by sqrt(1+t*t). Preserve relative accuracy close to zero and in both tails.",
        "assert np.allclose(smoothed_sign(np.array([-1.,0.,1.])),[-1/np.sqrt(2.),0.,1/np.sqrt(2.)])",
        """import math
for v in [np.random.default_rng(132).normal(size=61),np.array([-2.e-222,3.e-98,1.e231,-2.e241]),np.zeros(5),np.array([.01])]:
 z=v.copy()
 actual=smoothed_sign(z)
 assert np.array_equal(z,v) and isinstance(actual,np.ndarray) and actual.shape==v.shape
 np.testing.assert_allclose(actual,[t/math.hypot(1.,t) for t in v],rtol=1.e-10,atol=0.)
""",
    ),
}
CONTROL = {
    "cauchy": """import numpy as np
def cauchy_penalty(x):
 a=np.abs(x)
 large=a>1.e90
 r=2*np.log(np.maximum(a,1))
 r[~large]=np.log1p(a[~large]**2)
 return r""",
    "participation": """import numpy as np
def participation_ratio(x):
 m=np.max(np.abs(x))
 if not m:return 0.
 p=(x/m)**2
 return p.sum()**2/np.dot(p,p)""",
    "smooth": """import numpy as np
def smoothed_sign(x):
 return x/np.hypot(x,1.)""",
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
    frozen["criterion"] = (
        "Exploratory numeric stress only. Include all errors. No pooling. Compare all arms by task, model and resource use. Three clusters cannot establish significance."
    )
    frozen["shards"] = SHARDS
    return frozen


@contextmanager
def study():
    with (
        patch.object(run, "ROOT", ROOT),
        patch.object(run, "SHARDS", SHARDS),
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
                "experiments.stress_policy.numeric",
                str(i),
                "--live",
            )
            return await p.wait()

        codes = await asyncio.gather(*(shard(i) for i in range(run.SHARDS)))
        run.demand(not any(codes), str(codes))


if __name__ == "__main__":
    asyncio.run(main())
