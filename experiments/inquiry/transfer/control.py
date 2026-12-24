import asyncio

from .projects import base, fixtures

GOOD = {
    "starlette": """from urllib.parse import quote,unquote
def dump(values):return ''.join(quote(v,safe='')+',' for v in values)
def load(payload):
    if not payload:return []
    if not payload.endswith(','):raise ValueError
    return [unquote(v) for v in payload[:-1].split(',')]
""",
    "digits": """import numpy as np
def transform(X,Z):
    def norm(a):
        b=a-a.mean(1,keepdims=True)
        s=np.linalg.norm(b,axis=1,keepdims=True)
        return b/np.where(s,s,1.)
    return norm(X),norm(Z)
def predict(X,y,X_test):
    a,b=transform(X,X_test)
    return y[(b@a.T).argmax(1)]
""",
    "window": """  have h := (layer_mem p).mp hp
  exact ⟨h, by rw [layer_mem]; omega, by rw [window_mem]; omega⟩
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
                        "  exact False" if case == "window" else "def f():return 0",
                        False,
                    )
                )["ok"]
            )


if __name__ == "__main__":
    asyncio.run(main())
