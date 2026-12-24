import asyncio

from .projects import base, fixtures

GOOD = {
    "httpx": """def encode(items):
    return ''.join(v.encode().hex()+'.' for v in items)
def decode(text):
    if not text:return []
    if not text.endswith('.'):raise ValueError
    return [bytes.fromhex(v).decode() for v in text[:-1].split('.')]
""",
    "penguins": """import numpy as np
def transform(X,Z):
    s=X.std(axis=0)
    return tuple((v-X.mean(0))/np.where(s,s,1) for v in (X,Z))
def predict(X,y,X_test):
    a,b=transform(X,X_test)
    return y[((b[:,None]-a)**2).sum(-1).argmin(1)]
""",
    "reserve": """  have w := (exact_gate cap keep u).mp room
  exact ⟨Reachable.worker h room, by omega, by omega⟩
""",
}


async def main():
    with fixtures():
        for case, s in GOOD.items():
            r = await base.grade(case, s, False)
            print(case, r["ok"], r.get("metrics", r["output"][-290:]))
            assert (
                r["ok"]
                and not (
                    await base.grade(
                        case,
                        "  exact False" if case == "reserve" else "def f():return 0",
                        False,
                    )
                )["ok"]
            )


if __name__ == "__main__":
    asyncio.run(main())
