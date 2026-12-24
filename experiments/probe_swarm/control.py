"""Offline grader controls. Never supplied to the sampler."""

import asyncio

from src.harness.probes import compile_laws, probe

from .projects import PROOFS, contract, grade

GOOD = {
    "httpx": """def pack(items):
    return b''.join(str(len(v)).encode()+b':'+v for v in map(str.encode, items))
def unpack(data):
    out=[]
    while data:
        n,colon,data=data.partition(b':')
        if not colon or not n.isdigit() or int(n)>len(data): raise ValueError
        out.append(data[:int(n)].decode())
        data=data[int(n):]
    return out
def response(items):
    import httpx
    return httpx.Response(200,content=pack(items),headers={'Content-Type':'application/octet-stream'})
""",
    "starlette": """def encode(pairs):
    from urllib.parse import urlencode,quote
    return urlencode(list(pairs),quote_via=quote)
def decode(text):
    from urllib.parse import parse_qsl
    return parse_qsl(text.replace('+','%2B'),keep_blank_values=True)
def update(url,pairs):return url.replace(query=encode(pairs))
""",
    "penguins": """import numpy as np
def transform(X,Z):
    a=X.min(axis=0)
    d=X.max(axis=0)-a
    return tuple((b-a)/np.where(d==0,1,d) for b in (X,Z))
def predict(X,y,X_test):
    a,b=transform(X,X_test)
    labels=np.unique(y)
    c=np.array([a[y==k].mean(0) for k in labels])
    return labels[np.abs(b[:,None]-c).sum(-1).argmin(1)]
""",
    "digits": """import numpy as np
def transform(X,Z):
    out=[]
    for a in (X,Z):
        b=a-a.mean(1,keepdims=True)
        s=np.linalg.norm(b,axis=1,keepdims=True)
        out.append(b/np.where(s,s,1))
    return out
def predict(X,y,X_test):
    a,b=transform(X,X_test)
    return y[(b@a.T).argmax(1)]
""",
    "layers": """  have he := (layer_mem p).mp hp
  constructor
  · apply (window_mem p).mpr
    omega
  constructor
  · rw [layer_mem]
    omega
  · rw [window_length, count]
""",
    "release": """  have w := Reachable.worker h room
  have hw := (exact_gate cap keep u).mp room
  constructor
  · apply finish_window w
    dsimp
    omega
  · omega
""",
}
MUTATIONS = {
    "httpx": ("len(v)", "len(v.decode())"),
    "starlette": ("keep_blank_values=True", "keep_blank_values=False"),
    "penguins": ("np.unique(y)", "np.unique(y)[::-1]"),
    "digits": ("np.where(s,s,1)", "s"),
}


async def main():
    for k, v in GOOD.items():
        r = await grade(k, v, False)
        print(k, r["ok"], r.get("metrics", r["output"][-450:]), flush=True)
        assert r["ok"]
        if k in PROOFS:
            assert not (await grade(k, "  exact False", False))["ok"]
        else:
            laws = compile_laws(contract(k)["goal"])
            correct = await probe(v, laws)
            broken = await probe(v.replace(*MUTATIONS[k]), laws)
            print(correct, broken, flush=True)
            assert correct and not correct.failed and broken and broken.failed
            assert not (await grade(k, v.replace(*MUTATIONS[k]), False))["ok"]


if __name__ == "__main__":
    asyncio.run(main())
