"""Post hoc localization only. No credit, no changes to frozen runtime or labels."""

import asyncio
import hashlib
from pathlib import Path

from .summary import FOLLOW, OUT, load, p

# Independent finite checks for the exact modules that produced conflicts.
# The other half of the integration test cannot hide a local failure here.
PROBES = {
    "concord": """from concord import wins
from itertools import product
bags=[x for n in range(4) for x in product(range(-1,2),repeat=n)]
for a,b in product(bags,repeat=2):
    assert wins(list(a),list(b)) == sum(1+(u>v)-(v>u) for u in a for v in b)""",
    "slots": """from slots import holes
from itertools import product
for n in range(6):
    for x in product(range(5),repeat=n):
        assert holes(list(x))==sum(i not in x for i in range(min(x),max(x))) if x else holes([])==0""",
    "shard": """from shard import cost
from itertools import product
bags=[[],[1,2],[0,2],[0,4],[0,2,4],[0,4,0]]
for n in range(4):
    for g in product(bags,repeat=n):
        sizes=[sum(i not in x for i in range(min(x),max(x))) if x else 0 for x in g]
        assert cost([x[:] for x in g])==sum(sorted(sizes)[:-1])""",
    "deletion": """from deletion import shortest
from itertools import product,groupby
for n in range(7):
    for a in product(range(3),repeat=n):
        expected=min((sum(1 for _ in groupby(a[:i]+a[i+1:])) for i in range(n)),default=0)
        assert shortest(list(a))==expected""",
    "bundles": """from bundles import pairs
from itertools import product,permutations
for n in range(5):
    for a in product([-3,-1,0,2],repeat=n):
        for t in range(-5,5):
            best=max(sum(x+y<=t for x,y in zip(b[::2],b[1::2])) for b in permutations(a))
            assert pairs(list(a),t)==best""",
    "quota": """from quota import minimum
from itertools import product,permutations
for n in range(5):
    for a in product([-3,-1,0,2],repeat=n):
        for k in range(4):
            expected=min((max(x+y for x,y in zip(b[:2*k:2],b[1:2*k:2])) for b in permutations(a)),default=None) if 0<2*k<=n else None
            assert minimum(list(a),k)==expected""",
}


async def main():
    p.run.require_integrity()
    results = []
    for folder in (OUT, FOLLOW):
        for (task, m, arm), row in load(folder).items():
            if not row["conflicts"]:
                continue
            raw = p.run.load(folder / f"{task}-{m}-{arm}.json")
            events = raw["runtime"]["claims"]
            for e in events:
                if e.get("state") != "conflict":
                    continue
                key = e["check"]
                start = next(
                    z
                    for z in events
                    if z.get("state") == "open" and z["claim"] == e["claim"]
                )
                match = (
                    hashlib.sha256(raw["answer"].get(key, "").encode()).hexdigest()
                    == start["source"]
                )
                deps = start.get("dependencies", [])
                files = {x[:-3]: raw["answer"][x[:-3]] for x in deps}
                files[key] = raw["answer"].get(key, "")
                case = {"modules": {k: [] for k in files}, "hidden": PROBES[key]}
                result = await p.lab.grade(case, files)
                if result.get("exit_code") == -1:
                    raise RuntimeError("Sandbox unavailable")
                results.append(
                    {
                        "series": 1 if folder == OUT else 2,
                        "job": row["job"],
                        "target": key,
                        "same_artifact": match,
                        "dependencies": deps,
                        "conflicts": e["conflicts"],
                        "returned_local_pass": result["ok"],
                        "project_pass": row["hidden"],
                    }
                )
    path = Path(__file__).with_name("diagnosis.json")
    if path.exists():
        if p.run.load(path) != results:
            raise ValueError("Diagnosis drift")
    else:
        p.run.save(path, results)
    for result in results:
        print(
            result["series"],
            result["job"],
            result["target"],
            result["same_artifact"],
            result["returned_local_pass"],
        )


if __name__ == "__main__":
    asyncio.run(main())
