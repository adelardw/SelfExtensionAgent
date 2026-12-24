"""Grader controls only. Never imported by the sampler or submitted as candidates."""

import asyncio

from ..projects import fixtures, suite

POS = {
    "httpx": """from email.utils import parsedate_to_datetime
from math import ceil
def schedule(responses,now,cap,total):
    out=[]
    for r in responses:
        if r.status_code not in (429,503):
            break
        fields=r.headers.get_list("retry-after")
        if len(fields)!=1:
            break
        x=fields[0].strip()
        try:
            if x.isascii() and x.isdigit():
                n=int(x)
            else:
                n=ceil((parsedate_to_datetime(x)-now).total_seconds())
        except (ValueError,TypeError,OverflowError):
            break
        n=min(cap,max(0,n))
        if n>total:
            break
        out.append(n)
        total-=n
    return out""",
    "starlette": """from urllib.parse import parse_qsl,urlencode
def overlay(url,changes):
    updates={k:list(v) if v is not None else [] for k,v in changes}
    pairs=[]
    seen=set()
    for k,v in parse_qsl(url.query,keep_blank_values=True):
        if k not in updates:
            pairs.append((k,v))
        elif k not in seen:
            pairs.extend((k,n) for n in updates[k])
            seen.add(k)
    for k,values in updates.items():
        if k not in seen:
            pairs.extend((k,n) for n in values)
    return url.replace(query=urlencode(pairs))""",
    "digits": """import numpy as np
def predict(X,y,X_test):
    x=X[:,:64]
    z=X_test[:,:64]
    d=np.sum(x*x,axis=1)-2*z@x.T
    return y[d.argmin(axis=1)]""",
    "mpg": """import numpy as np
def predict(X,y,X_test):
    x=X[:,:6]
    z=X_test[:,:6]
    def phi(t):
        a=(t-x.mean(0))/x.std(0)
        return np.column_stack([a,a*a,np.ones(len(a))])
    return phi(z)@np.linalg.lstsq(phi(x),y,rcond=None)[0]""",
}


async def main():
    with fixtures():
        for case, body in POS.items():
            r = await suite.grade(case, body, False)
            print(case, r["ok"], r.get("metrics", r.get("output", "")[-250:]))
            if not r["ok"]:
                raise RuntimeError(case)


if __name__ == "__main__":
    asyncio.run(main())
