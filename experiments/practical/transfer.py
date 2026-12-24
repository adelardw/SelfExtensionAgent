"""One new ML specification and one regression. Fresh splits for both."""

import argparse
import asyncio
from unittest.mock import patch

from . import projects, rescore, run

ROOT = run.ROOT / "transfer"
SEEDS = (91333, 94741, 95467, 96269, 98431)
CASES = ("digits", "penguins")
ML = (
    *projects.ML["digits"][:2],
    0.91,
    """Classify handwritten digits by one nearest neighbor after standardization.
def transform(X, Z) returns two matrices after subtracting the training column mean and dividing by the training population standard deviation of each column. Use one for zero divisors.
def predict(X, y, X_test) uses transform and finds the single nearest training row by squared Euclidean distance for each test row. Return original labels. First training row wins ties. Accept any positive number of columns.
transform(X, Z) is batch invariant.
predict(X, y, Z) is batch invariant.
predict(X, y, Z) chooses the first label when all training rows are identical.
""",
)
PUBLIC = """a,b=transform(X=np.array([[1.,2.],[1.,4.]]),Z=np.array([[4.,1.]]))
assert np.allclose(a,[[0,-1],[0,1]]) and np.allclose(b,[[3,-2]])
"""
HIDDEN = """rng=np.random.default_rng(1407)
for n,m,d in [(1,3,7),(15,24,5),(100,7,10)]:
    x=rng.normal(size=(n,d))*np.arange(d)
    z=rng.normal(size=(m,d))
    y=np.arange(n)*19-100
    mu=x.mean(0)
    scale=x.std(0)
    scale[scale==0]=1
    a,b=transform(x,z)
    assert a.shape==x.shape and b.shape==z.shape
    assert np.allclose(a,(x-mu)/scale) and np.allclose(b,(z-mu)/scale)
    assert list(predict(x,y,z))==[y[(((x-v)/scale)**2).sum(1).argmin()] for v in z]
assert list(predict(np.array([[0.],[2.]]),np.array([15,-5]),np.array([[1.]])))==[15]
"""


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=(*CASES, "score", "freeze"))
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    if (
        not __debug__
        or run.inspect()["status"] != "verified"
        or any(run.version(k) != v for k, v in run.base.VERSIONS.items())
    ):
        raise RuntimeError("integrity or dependencies")
    with (
        run.fixtures(),
        patch.object(projects, "CASES", CASES),
        patch.object(run, "HELD", ("digits",)),
        patch.object(run.base, "SEEDS", SEEDS),
        patch.dict(run.base.ML, digits=ML),
        patch.dict(run.base.PUBLIC, digits=PUBLIC),
        patch.dict(run.base.HIDDEN, digits=HIDDEN),
    ):
        spec = {
            "sources": run.fingerprint(run.source_hashes()),
            "scripts": run.fingerprint(
                [run.Path(m.__file__).read_text() for m in (projects, run, rescore)]
                + [run.Path(__file__).read_text()]
            ),
            "config": {a: run.settings(a) for a in run.ARMS},
            "prompt": run.PROMPT,
            "tasks": {k: run.base.contract(k) for k in CASES},
            "seeds": list(SEEDS),
            "order": {"digits": list(run.ARMS), "penguins": list(reversed(run.ARMS))},
            "success": "done AND public AND independent grade. No retries.",
        }
        run.freeze(ROOT / "manifest.json", spec)
        with patch.object(run, "ROOT", ROOT):
            if args.case == "score":
                await rescore.rescore()
            elif args.live and args.case in CASES:
                for arm in spec["order"][args.case]:
                    await run.live(args.case, arm, spec)


if __name__ == "__main__":
    asyncio.run(main())
