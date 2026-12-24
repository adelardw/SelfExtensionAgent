import asyncio

from .projects import base, fixtures

GOOD = {
    "starlette": """def dump(items):
    from urllib.parse import quote
    return ''.join(quote(s,safe='')+chr(10) for s in items)
def load(text):
    from urllib.parse import unquote
    if not text:return []
    return [unquote(s) for s in text.removesuffix(chr(10)).split(chr(10))]""",
    "digits": """import numpy as np
def transform(X,Z):
    return (X>7).astype(float),(Z>7).astype(float)
def predict(X,y,X_test):
    a,b=transform(X,X_test)
    return y[(a.sum(1)-2*b@a.T).argmin(1)]""",
    "queue": """  constructor
  · simp [ordered]
  · simp [ordered, Nat.add_assoc]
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
                        "  exact False" if case == "queue" else "def f():return 0",
                        False,
                    )
                )["ok"]
            )


if __name__ == "__main__":
    asyncio.run(main())
