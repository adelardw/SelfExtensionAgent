"""Exploratory numeric stress tests on frozen candidates, no generation."""

import json

from .audit import ARMS, ROOT, audit, read
from .run import checked, inspect, integration

# One probe for every reusable unit, plus close comparisons in consumers.
UNITS = {
    "paths": "unit(iter(['/a/../b','/b/./','/../../'])) == ['/b','/']",
    "confusion": "unit(iter([(0,1,2**80)])) == {0:(0,0,2**80),1:(0,2**80,0)}",
    "rational": "unit(iter([(2**1100,1),(1,1),(2**1100+1,2**1100)])) == [(1,1),(2**1100+1,2**1100),(2**1100,1)]",
    "segments": "unit(iter([2**80+1,2**80,-2**80])) == [(-2**80,-2**80),(2**80,2**80+1)]",
    "bins": "unit(iter([(1,2**80),(1,-2**80)])) == {1:(2,0,2**161)}",
    "poly": "unit(iter([(2**80,1),(3,-1),(2**80,-1)])) == [(3,-1)]",
    "changes": "unit(iter([(2**80,0),(2**80+1,1),(2**80+2,1)])) == [(2**80,0),(2**80+1,1)]",
    "votes": "unit(iter([(0,0,2**80),(0,1,2**80+1)])) == {0:(1,2**80+1,2**81+1)}",
    "residues": "unit(iter([(2**80+1,2**81+1)])) == [(2**81+1,-2**80)]",
}
EXTRA = {
    "bins/energy": "total(iter([(0,2**80),(1,2**80+1)])) == 1",
    "votes/majority": "total(iter([(0,0,2**80),(0,1,2**80-1)])) == [0]",
    "votes/weakest": "total(iter([(0,0,2**80+1),(0,1,2**80),(1,0,1),(1,1,1)])) == 1",
    "votes/sum": "total(iter([(0,0,2**80+1),(0,1,2**80)])) == 2**80",
    "changes/jump": "total(iter([(2**80,1),(2**80+1,-2**80),(2**80+2,2)])) == 2**80+2",
    "residues/weight": "total(iter([(2**80+1,2**81+1)])) == -(2**80)*(2**81+1)",
}


def stress():
    if inspect()["status"] != "verified":
        raise RuntimeError("integrity")
    data = audit()
    failures = {k: [] for k in ARMS[:-1]}
    for folder in (ROOT, ROOT / "compose", ROOT / "revise"):
        for row, cell in zip(
            read(folder / "selection.json"),
            read(folder / "report.json")["cells"],
            strict=True,
        ):
            if not cell["strict"]:
                continue
            name = row["family"] + "/" + row["task"]
            src = row["source"]
            if not checked(src, UNITS[row["family"]]) or (
                name in EXTRA and not integration(src, EXTRA[name])
            ):
                failures[row["arm"]].append(name)
    return {
        "failed_after_initial_pass": failures,
        "retained": {
            arm: data["totals"][arm]["passed"] - len(names)
            for arm, names in failures.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(stress(), indent=2, sort_keys=True))
