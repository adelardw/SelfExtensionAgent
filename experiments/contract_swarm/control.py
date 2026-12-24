"""Grader controls only. Never imported by the sampler."""

import asyncio

from .projects import grade

GOOD = {
    "httpx": """def fields(response):
    out={}
    for line in response.headers.get_list('vary'):
        for item in line.split(','):
            k=item.strip().lower()
            if k=='*': return None
            if k:out[k]=1
    return tuple(out)
def cache_key(response,request):
    names=fields(response)
    if names is not None:
        return tuple((k,tuple(v.strip() for v in request.headers.get_list(k))) for k in names)
""",
    "starlette": """def group(params):
    out={}
    for k,v in params.multi_items():out[k]=out.get(k,())+(v,)
    return out
def retain(url,allowed):
    from urllib.parse import parse_qsl,urlencode
    ok=set(allowed)
    return url.replace(query=urlencode([(k,v) for k,v in parse_qsl(url.query,keep_blank_values=True) if k in ok]))
""",
    "digits": """import numpy as np
def transform(X,Z):
    def one(x):
        n=np.linalg.norm(x,axis=1,keepdims=True)
        return x/np.where(n,n,1)
    return one(X),one(Z)
def predict(X,y,X_test):
    a,b=transform(X,X_test)
    return y[(np.sum(a*a,axis=1)-2*b@a.T).argmin(axis=1)]
""",
    "penguins": """import numpy as np
def transform(X,Z):
    m=np.nan_to_num(np.nanmedian(X,axis=0))
    a,b=[np.where(np.isnan(x),m,x) for x in (X,Z)]
    s=a.std(0)
    return tuple((v-a.mean(0))/np.where(s,s,1) for v in (a,b))
def predict(X,y,X_test):
    a,b=transform(X,X_test)
    labels=np.unique(y)
    c=np.array([a[y==k].mean(0) for k in labels])
    return labels[np.sum((b[:,None]-c)**2,axis=2).argmin(axis=1)]
""",
    "batch": """  constructor
  · simp [ordered, Nat.add_assoc]
  · simp [ordered]
""",
    "window": """  exact ⟨Reachable.worker h room, by have := after_worker room; omega⟩
""",
}


async def main():
    for k, v in GOOD.items():
        r = await grade(k, v, False)
        print(k, r["ok"], r.get("metrics", r["output"][-350:]), flush=True)
        assert r["ok"]
        assert not (
            await grade(
                k, "  sorry" if k in ("batch", "window") else "def f():return 0", False
            )
        )["ok"]


if __name__ == "__main__":
    asyncio.run(main())
