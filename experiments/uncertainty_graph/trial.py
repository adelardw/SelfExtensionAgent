"""Fixed, paired exploratory test. Never expose withheld assertions to the runtime."""

import asyncio
import json
import sys
from contextvars import ContextVar
from pathlib import Path
from unittest.mock import patch

from experiments.unified_runtime import projects as p
from src.harness.collective_policy import Intervention

OUT = Path(__file__).parent / "runs"
ARMS = ("base", "blind", "peer")
TASKS = {
    "lease": {
        "task": """Implement two Python modules. In slots.py implement holes(xs) for a list of nonnegative integer IDs, returning the number of missing integers strictly between minimum and maximum. Ignore repeats. Empty gives zero. In shard.py implement cost(groups) using holes from slots. Return the sum of holes across groups excluding exactly one group with highest holes, or zero when no groups. Do not mutate inputs. Only stdlib.""",
        "modules": {
            "slots": ["from slots import holes\nassert holes([1,4]) == 2"],
            "shard": ["from shard import cost\nassert cost([[1,4],[2,4]]) == 1"],
        },
        "hidden": """from slots import holes
from shard import cost
from itertools import product
def ref(x):
    return sum(k not in x for k in range(min(x),max(x))) if x else 0
for n in range(5):
    for x in product(range(4),repeat=n):
        a=list(x)
        assert holes(a)==ref(x) and a==list(x)
        g=[a, a[:], [2,6], []]
        vals=list(map(ref,g))
        assert cost(g)==sum(vals)-max(vals) and a==list(x)
assert cost([])==cost([[1,7]])==0""",
    },
    "packing": {
        "task": """Implement two Python modules. In bundles.py implement pairs(xs, t) returning the largest count of disjoint pairs of distinct indices whose values sum to at most t. Inputs are lists of integers, possibly negative. In quota.py implement minimum(xs, k) using pairs from bundles, returning the smallest integer t allowing at least k such pairs. Return None if k is not positive or infeasible. Never mutate the list. Only stdlib.""",
        "modules": {
            "bundles": ["from bundles import pairs\nassert pairs([1,3,7],4)==1"],
            "quota": ["from quota import minimum\nassert minimum([1,2,4],1)==3"],
        },
        "hidden": """from bundles import pairs
from quota import minimum
from itertools import combinations_with_replacement
def options(x):
    if not x:
        yield []
        return
    yield from options(x[1:])
    for i in range(1,len(x)):
        for y in options(x[1:i]+x[i+1:]):
            yield [x[0]+x[i]]+y
for n in range(6):
    for x in combinations_with_replacement([-4,-1,0,3,6],n):
        y=list(reversed(x))
        o=list(options(x))
        for t in [-8,-1,0,2,6,12]:
            assert pairs(y,t)==max(len(z) for z in o if all(a<=t for a in z))
        for k in [0,1,2,3]:
            assert minimum(y,k)==min((max(z) for z in o if k>0 and len(z)==k),default=None)
        assert y==list(reversed(x))""",
    },
    "scores": {
        "task": """Implement two Python modules. In concord.py implement wins(pos, neg) for lists of integer model scores. Return twice the number of positive-negative index pairs where the positive score is higher, plus the number tied. Count multiplicity. In metrics.py implement auc(scores, labels) using wins from concord. Given equally long lists of integers and binary labels, return the fraction of pos-neg pairs won counting ties as half a win. Missing class gives None. Do not mutate inputs. Only stdlib.""",
        "modules": {
            "concord": ["from concord import wins\nassert wins([2],[1])==2"],
            "metrics": ["from metrics import auc\nassert auc([2,1],[1,0])==1"],
        },
        "hidden": """from concord import wins
from metrics import auc
from itertools import product
for n in range(5):
    for a in product([-2,0,4],repeat=n):
        for y in product([0,1],repeat=n):
            pos=[v for v,l in zip(a,y) if l]
            neg=[v for v,l in zip(a,y) if not l]
            pts=sum(1+(u>v)-(v>u) for u in pos for v in neg)
            assert wins(pos[:],neg[:])==pts
            x=list(a)
            assert auc(x,list(y))==(pts/(2*len(pos)*len(neg)) if pos and neg else None)
            assert x==list(a)""",
    },
    "bursts": {
        "task": """Implement two Python modules. In peaks.py implement peak(xs) for a list of signed integer changes. Return the largest sum over a nonempty contiguous subarray, zero for empty only. In ring.py implement circular(xs) using peak from peaks. Return the largest sum over a nonempty circular contiguous segment visiting each index at most once, zero for empty only. No mutation. Only stdlib.""",
        "modules": {
            "peaks": ["from peaks import peak\nassert peak([1,-3,2])==2"],
            "ring": ["from ring import circular\nassert circular([1,-3,2])==3"],
        },
        "hidden": """from peaks import peak
from ring import circular
from itertools import product
for n in range(6):
    for x in product([-4,-2,0,3],repeat=n):
        a=list(x)
        assert peak(a)==max((sum(x[i:j]) for i in range(n) for j in range(i+1,n+1)),default=0)
        assert circular(a)==max((sum((x+x)[i:i+j]) for i in range(n) for j in range(1,n+1)),default=0)
        assert a==list(x)""",
    },
}


def manifest():
    p.run.require_integrity()
    jobs = []
    for i, (key, case) in enumerate(TASKS.items()):
        for m, model in enumerate(p.run.MODELS):
            for j in range(3):
                arm = (i + j + m) % 3
                cfg = p.settings(case, model, True)
                cfg.update(
                    swarm_module_drafts=True,
                    swarm_uncertainty=arm != 0,
                    swarm_panel_errors=0,
                )
                jobs.append([key, m, arm, cfg])
    return {
        "runtime": p.run.fingerprint(p.run.source_hashes()),
        "scripts": {
            f.name: p.run.fingerprint(f.read_text())
            for f in (Path(__file__), Path(p.__file__), Path(p.lab.__file__))
        },
        "protocol": "One fresh solve per cell. Strict done and public gates and hidden and within all caps. No restarts. Base vs challenge without or with inputs. Only new challenge assignment changes. No memory.",
        "arms": ARMS,
        "jobs": jobs,
    }


async def main(action):
    spec = json.loads(json.dumps(manifest()))
    if action == "freeze":
        OUT.mkdir()
        p.run.save(OUT / "manifest.json", spec)
        return
    if spec != p.run.load(OUT / "manifest.json"):
        raise ValueError("Manifest drift")
    jobs = spec["jobs"]
    if action == "live":
        assign = Intervention.assign
        blind = ContextVar("blind", default=False)

        async def attempt(job):
            print(job[:3], flush=True)
            blind.set(job[2] == 1)
            await p.attempt(job)

        def control(self, channel):
            if channel == "challenge-input" and blind.get():
                with patch.object(self, "mode", "hold"):
                    return assign(self, channel)
            return assign(self, channel)

        with patch.object(Intervention, "assign", control):
            for i in range(0, len(jobs), 3):
                await asyncio.gather(*(attempt(job) for job in jobs[i : i + 3]))
        return
    if action != "report":
        raise ValueError(action)
    rows = []
    for key, m, arm, cfg in jobs:
        r = p.run.load(OUT / f"{key}-{m}-{arm}.json")
        if r["job"] != [key, m, arm]:
            raise ValueError("Assignment drift")
        hidden = await p.lab.grade(TASKS[key], r["answer"])
        if hidden.get("exit_code") == -1:
            raise RuntimeError("Sandbox unavailable")
        u = r["used"]
        within = (
            u["tokens"] <= cfg["max_total_tokens"]
            and u["cost"] <= cfg["max_cost_usd"]
            and max(len(r["admitted"]), u["calls"]) <= 16
            and r["seconds"] <= cfg["max_wall_seconds"]
        )
        ready = (
            not r["error"]
            and r["status"] == "done"
            and within
            and set(r["passed"]) == set(cfg["required_checks"])
        )
        rt = r["runtime"] or {}
        rows.append(
            {
                "job": r["job"],
                "solved": bool(ready and hidden["ok"]),
                "done": r["status"] == "done",
                "hidden": hidden["ok"],
                "within": within,
                "calls": u["calls"],
                "tokens": u["tokens"],
                "cost": u["cost"],
                "states": [ev.get("state", "skip") for ev in rt.get("claims", [])],
                "peers": sum(
                    e["returned"] and e["edge"] == "peer_evidence"
                    for e in rt.get("edges", [])
                ),
                "hash": p.run.fingerprint(r),
            }
        )
    path = OUT / "report.json"
    if path.exists():
        if rows != p.run.load(path):
            raise ValueError("Results drift")
    else:
        p.run.save(path, rows)
    for i, arm in enumerate(ARMS):
        sample = [r for r in rows if r["job"][2] == i]
        print(
            arm,
            {
                k: sum(r[k] for r in sample)
                for k in (
                    "solved",
                    "done",
                    "hidden",
                    "within",
                    "calls",
                    "tokens",
                    "cost",
                    "peers",
                )
            },
        )


if __name__ == "__main__":
    with patch.object(p, "TASKS", TASKS), patch.object(p, "OUT", OUT):
        asyncio.run(main(sys.argv[1]))
