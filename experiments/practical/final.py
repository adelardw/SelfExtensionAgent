"""Final paired evaluation with a new paired-classification specification."""

import argparse
import asyncio
from unittest.mock import patch

from . import projects, rescore, run, transfer

ROOT = run.ROOT / "final"
SEEDS = (100333, 101411, 103801, 104717, 106747)
CASES = ("centroids", "digits", "penguins", "starlette", "graph", "gate", "httpx")
ML = (
    *projects.ML["penguins"][:2],
    0.87,
    """Classify penguins using nearest class means.
def transform(X, Z) returns two matrices after subtracting the training column mean and dividing by the training column range (maximum minus minimum). Use one for zero divisors.
def predict(X, y, X_test) uses transform and assigns the label of the nearest class centroid (coordinate-wise arithmetic mean) by Manhattan distance. On equal distances use smallest label. Accept any positive number of columns.
transform(X, Z) is batch invariant.
predict(X, y, Z) is batch invariant.
predict(X, y, Z) chooses the smallest label when all training rows are identical.
""",
)
PUBLIC = """a,b=transform(X=np.array([[2.,2.],[2.,4.]]),Z=np.array([[4.,1.]]))
assert np.allclose(a,[[0,-.5],[0,.5]]) and np.allclose(b,[[2.,-1.]])
"""
HIDDEN = """rng=np.random.default_rng(7633)
for n,m,d in [(1,3,7),(15,24,5),(100,7,10)]:
    x=rng.normal(size=(n,d))*np.arange(d)
    z=rng.normal(size=(m,d))
    y=rng.choice([19,-18,2024],size=n)
    mu=x.mean(0)
    scale=np.ptp(x,axis=0)
    scale[scale==0]=1
    a,b=transform(x,z)
    assert a.shape==x.shape and b.shape==z.shape
    assert np.allclose(a,(x-mu)/scale) and np.allclose(b,(z-mu)/scale)
    ids=np.unique(y)
    centers=np.array([x[y==k].mean(axis=0) for k in ids])
    assert list(predict(x,y,z))==[ids[np.abs((centers-v)/scale).sum(1).argmin()] for v in z]
assert list(predict(np.array([[0.],[2.]]),np.array([15,-5]),np.array([[1.]])))==[-5]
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
    split = run.base.split

    def dataset(root, case, seed):
        return split(root, "penguins" if case == "centroids" else case, seed)

    with (
        run.fixtures(),
        patch.object(projects, "CASES", CASES),
        patch.object(run, "HELD", ("centroids",)),
        patch.object(run.base, "SEEDS", SEEDS),
        patch.object(run.base, "split", dataset),
        patch.dict(run.base.ML, digits=transfer.ML, centroids=ML),
        patch.dict(run.base.PUBLIC, digits=transfer.PUBLIC, centroids=PUBLIC),
        patch.dict(run.base.HIDDEN, digits=transfer.HIDDEN, centroids=HIDDEN),
    ):
        spec = {
            "sources": run.fingerprint(run.source_hashes()),
            "scripts": run.fingerprint(
                [
                    run.Path(m.__file__).read_text()
                    for m in (projects, run, rescore, transfer)
                ]
                + [run.Path(__file__).read_text()]
            ),
            "config": {a: run.settings(a) for a in run.ARMS},
            "prompt": run.PROMPT,
            "tasks": {k: run.base.contract(k) for k in CASES},
            "seeds": list(SEEDS),
            "order": {
                k: list(run.ARMS if i % 2 == 0 else reversed(run.ARMS))
                for i, k in enumerate(CASES)
            },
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
