"""Directed controls, kept separate from frozen cloud trials. No model calls."""

import asyncio

from src.harness.probes import compile_laws, probe

from .control import GOOD, MUTATIONS
from .run import ROOT, contract, engine, grade

# Include both errors within the law family and violations outside it.
OTHER = {
    "httpx": ("not n.isdigit()", "not n.strip().isdigit()"),
    "starlette": ("text.replace('+','%2B')", "text"),
    "penguins": (
        "return tuple((b-a)/np.where(d==0,1,d) for b in (X,Z))",
        "return tuple((b-a)/np.where(d==0,2,d) for b in (X,Z))",
    ),
    "digits": ("b/np.where(s,s,1)", "np.where(s==0,1,b/np.where(s,s,1))"),
}


async def main():
    report = []
    for case in MUTATIONS:
        laws = compile_laws(contract(case)["goal"])
        for label, mutation in [
            ("control", None),
            ("target", MUTATIONS[case]),
            ("outside", OTHER[case]),
        ]:
            text = GOOD[case]
            if mutation:
                assert mutation[0] in text
                text = text.replace(*mutation)
            public = (await grade(case, text))["ok"]
            hidden = (await grade(case, text, False))["ok"]
            assert hidden == (mutation is None)
            receipt = await probe(text, laws)
            assert receipt is not None
            row = {
                "case": case,
                "variant": label,
                "public": public,
                "hidden": hidden,
                "rejected": bool(receipt.failed),
                "witnesses": receipt.witnesses,
            }
            print(case, label, public, hidden, row["rejected"], flush=True)
            report.append(row)
    engine.freeze(ROOT / "mutations.json", report)


if __name__ == "__main__":
    asyncio.run(main())
