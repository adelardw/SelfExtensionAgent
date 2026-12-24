"""Post-hoc boundary checks on all frozen public successes. No API."""

import json
from functools import lru_cache

from ..run import ARMS, ROOT, check, engine, fingerprint, inspect

PROBES = {
    "hypot": "all(unit(x,y)==math.isqrt(x*x+y*y) for x in bounds for y in bounds)",
    "diagonal": "all(unit(x,y)==math.isqrt(x*x-y*y) for x in bounds for y in bounds if x>=y>=0)",
    "bins": "all(unit(x,y)==math.isqrt(x+y) for x in bounds for y in bounds if min(x,y)>=0)",
    "canvas": "all(unit(x,y)==up(x*y) for x in bounds for y in bounds if min(x,y)>=0)",
    "margin": "all(unit(x,y)==up(x+y)+2 for x in bounds for y in bounds if min(x,y)>=0)",
    "surplus": "all(unit(x,y)==up(x+y)**2-x-y for x in bounds for y in bounds if min(x,y)>=0)",
    "pack": "all(unit(x,y)==-((-3*x)//y) for x in bounds for y in bounds if x>=0 and y>0)",
    "align": "all(unit(x,y)==-((-x)//y)*y for x in bounds for y in bounds if y>0)",
    "charge": "all(unit(x,y)==-7*((5-x)//y) for x in bounds for y in bounds if x>=5 and y>0)",
    "leading": "all(unit(c+'1',0) is ('0'<=c<='9') for c in alphabet)",
    "positions": "unit(alphabet,0)==[i for i,c in enumerate(alphabet) if '0'<=c<='9']",
    "strip": "unit(alphabet,0)==''.join(c for c in alphabet if not ('0'<=c<='9'))",
    "nearest": "all(unit(x,y)==round(Fraction(x,y)) for x in bounds for y in bounds if x>=0 and y>0)",
    "decimal": "all(unit(c,0) is c.isdecimal() for c in alphabet)",
    "floor": "all(unit(x,y)==x//y for x in bounds for y in bounds if y>0)",
    "unique": "all(unit(xs,0)==list(dict.fromkeys(xs)) for xs in ([],bounds,bounds[::-1],bounds*2))",
}
SETUP = """True
import math
from fractions import Fraction
bounds=[s*(2**n+i) for s in (-1,1) for n in (0,5,54,80,400,1200) for i in (-1,0,1)]
alphabet=''.join(chr(i) for i in range(65536))
def up(n):
    return math.isqrt(n-1)+1 if n else 0
assert """


@lru_cache(maxsize=64)
def stress(src, name):
    return check(src, SETUP + PROBES[name])


def run():
    assert inspect()["status"] == "verified"
    for path, digest in json.loads((ROOT / "manifest.json").read_bytes())[
        "files"
    ].items():
        assert fingerprint((ROOT.parents[1] / path).read_text()) == digest
    data = json.loads((ROOT / "selection.json").read_bytes())
    original = json.loads((ROOT / "report.json").read_bytes())
    result = {}
    for arm in ARMS:
        passed = original[arm]["passed"]
        keep = [
            r["name"]
            for r in data
            if r["arm"] == arm
            and r["name"] in passed
            and stress(r["source"], r["name"])
        ]
        result[arm] = {"passed": keep, "lost": sorted(set(passed) - set(keep))}
        print(arm, len(keep), result[arm]["lost"])
    engine.freeze(ROOT / "audit" / "report.json", result)


if __name__ == "__main__":
    run()
