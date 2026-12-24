import asyncio

from .projects import fixtures, suite

POS = {
    "prefixes": """  have a := (layer_mem p).mp hp
  have b := (window_mem q).mp hq
  constructor
  · apply fits
    exact .cons (by rw [List.length_append, a]; omega) (.cons b .nil)
  · rw [List.length_append, a]
    omega
""",
    "cover": """  rw [protect_coverage ok shape necessary old xs ha]
  exact (success_iff ok _ _).mp (reserve ok n xs ys h)
""",
}


async def main():
    with fixtures():
        for key, body in POS.items():
            r = await suite.grade(key, body, False)
            print(key, r["ok"], r["output"][-390:])
            assert r["ok"]
            assert not (await suite.grade(key, "  sorry", True))["ok"]
        for key in ("httpx", "starlette", "digits", "mpg"):
            assert not (await suite.grade(key, "def predict(*args): return []", False))[
                "ok"
            ]


if __name__ == "__main__":
    asyncio.run(main())
