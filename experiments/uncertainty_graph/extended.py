"""Post hoc sensitivity of frozen decisions to a wider behavioral test suite."""

import asyncio
from pathlib import Path

from .diagnose import PROBES
from .finish.trial2 import NEW
from .summary import FOLLOW, OUT, load, p
from .trial import TASKS

EXTRA = {
    "lease": PROBES["slots"] + "\n" + PROBES["shard"],
    "scores": PROBES["concord"]
    + """
from metrics import auc
for a,b in product(bags,repeat=2):
    vals=list(a+b)
    y=[1]*len(a)+[0]*len(b)
    expected=sum((i>j)+.5*(i==j) for i in a for j in b)/(len(a)*len(b)) if a and b else None
    assert auc(vals,y)==expected""",
    "packing": PROBES["bundles"] + "\n" + PROBES["quota"],
    "bursts": """from peaks import peak
from ring import circular
from itertools import product
for n in range(1,7):
    for x in product([-7,-1,0,1],repeat=n):
        assert peak(list(x))==max(sum(x[i:j]) for i in range(n) for j in range(i+1,n+1))
        assert circular(list(x))==max(sum((x+x)[i:i+l]) for i in range(n) for l in range(1,n+1))""",
    "sampling": PROBES["deletion"]
    + """
from runs import folded
for x in product([-5,0,3],repeat=6):
    assert folded(list(x))==[k for k,g in groupby(x)]""",
    "mergecost": """from rotation import best
from inversions import moves
from itertools import product
for x in product([-2,0,5],repeat=6):
    def score(y):
        return sum(a>b for i,a in enumerate(y) for b in y[i+1:])
    assert moves(list(x))==score(x)
    assert best(list(x))==min(range(6),key=lambda i:score(x[i:]+x[:i]))""",
}


async def main():
    p.run.require_integrity()
    results = []
    for series, folder in enumerate((OUT, FOLLOW), 1):
        for (task, m, arm), r in load(folder).items():
            answer = p.run.load(folder / f"{task}-{m}-{arm}.json")["answer"]
            case = dict({**TASKS, **NEW}[task], hidden=EXTRA[task])
            result = await p.lab.grade(case, answer)
            if result["exit_code"] == -1:
                raise RuntimeError("Sandbox unavailable")
            results.append(
                {
                    "series": series,
                    "job": r["job"],
                    "original": r["solved"],
                    "hidden": r["hidden"],
                    "extended": result["ok"],
                    "joint": r["solved"] and result["ok"],
                }
            )
    path = Path(__file__).with_name("extended.json")
    if path.exists():
        if p.run.load(path) != results:
            raise ValueError("Regrade drift")
    else:
        p.run.save(path, results)
    for r in results:
        if r["hidden"] and not r["extended"]:
            print("additional rejection", r)


if __name__ == "__main__":
    asyncio.run(main())
