import asyncio

from .projects import base, fixtures

GOOD = {
    "httpx": """def pages(count,size):
    if count<0 or size<=0:raise ValueError
    return -(-count//size)
def spans(count,size):
    return [(i*size,min(count,(i+1)*size)) for i in range(pages(count,size))]
def locate(offset,size):
    if offset<0 or size<=0:raise ValueError
    return divmod(offset,size)
""",
    "penguins": """import numpy as np
def transform(X,Z):
    m=np.median(X,0)
    d=np.percentile(X,75,0)-np.percentile(X,25,0)
    return tuple((a-m)/np.where(d,d,1) for a in (X,Z))
def predict(X,y,X_test):
    a,b=transform(X,X_test)
    labels=np.unique(y)
    c=np.array([np.median(a[y==i],0) for i in labels])
    return labels[((b[:,None]-c)**2).sum(-1).argmin(1)]
""",
    "gate": """  have w := (exact_gate cap keep u).mp room
  exact ⟨by omega,by omega, Reachable.primary h (by omega)⟩
""",
}


async def main():
    with fixtures():
        for case, s in GOOD.items():
            r = await base.grade(case, s, False)
            print(case, r["ok"], r.get("metrics", r["output"][-300:]))
            assert (
                r["ok"]
                and not (
                    await base.grade(
                        case,
                        "  exact False" if case == "gate" else "def f():return 0",
                        False,
                    )
                )["ok"]
            )


if __name__ == "__main__":
    asyncio.run(main())
