"""Populate the study from the immutable, public Exercism release."""

import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path

from experiments.contrast_fork import cohort as ex
from experiments.contrast_line.design import MODELS, dump, sha

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "data/eval/contrast-feedback"
ROLES = [
    "Repair the earliest failed example with a minimal change. Preserve correct results.",
    "Reconstruct the algorithm independently. Check edge cases and output types.",
    "Derive a direct formula for numbers, sums, products and arithmetic. Check precision.",
    "Trace each step of the game or process. Check order, rules and state transitions.",
    "Trace a sequence of strings or characters. Check spaces, letters, lines and formatting.",
    "Check indices, lists, matrix shape, positions, graph paths and empty collections.",
    "Inspect syntax and imports, function signature, keys and runtime errors.",
]


def split():
    if sha(ex.ZIP.read_bytes()) != ex.PIN:
        raise ValueError("archive")
    prior = set(json.loads((ex.HERE / "public.json").read_bytes()))
    public = {}
    audit = {}
    with zipfile.ZipFile(ex.ZIP) as z:
        names = set(z.namelist())
        for path in sorted(names):
            if "/exercises/" not in path or not path.endswith("/canonical-data.json"):
                continue
            base = path.removesuffix("canonical-data.json")
            p = json.loads(z.read(path))
            k = p["exercise"].replace("-", "_")
            if k in prior or "cipher" in k or base + ".deprecated" in names:
                continue
            doc = next(
                z.read(base + f).decode().strip()
                for f in ("instructions.md", "description.md")
                if base + f in names
            )
            if len(doc.encode()) > 5500:
                continue
            pools = defaultdict(dict)
            for t in ex.leaves(p["cases"]):
                pools[t["property"]].setdefault(ex.key(t["input"]), t)
            if not pools:
                continue
            prop = min(pools, key=lambda a: (-len(pools[a]), a))
            if len(pools[prop]) < 4:
                continue
            rows = sorted(
                pools[prop].values(),
                key=lambda t: sha(("feedback/" + t["uuid"]).encode()),
            )
            tests = [[[r["input"]], repr(r["expected"])] for r in rows]
            public[k] = {"instructions": doc, "property": prop, "tests": tests[:2]}
            audit[k] = tests[2:]
    return public, audit


def manifest():
    from src.security.integrity import source_hashes

    public, audit = split()
    rng = random.Random(310722)
    jobs = [
        [k, m, rng.sample("ABD", 3)] for k in sorted(public) for m in sorted(MODELS)
    ]
    rng.shuffle(jobs)
    return {
        "models": MODELS,
        "exercises": len(public),
        "held": sum(map(len, audit.values())),
        "jobs": jobs,
        "release": ex.PIN,
        "runtime": sha(dump(source_hashes()).encode()),
        "files": {
            path: sha((HERE / path).read_bytes())
            for path in [
                "design.py",
                "run.py",
                "report.py",
                "grade.py",
                "protocol.md",
                "../contrast_repair/dataset.py",
                "../contrast_line/report.py",
                "../contrast_fork/cohort.py",
            ]
        },
        "public": sha(dump(public).encode()),
        "audit": sha(dump(audit).encode()),
    }


if __name__ == "__main__":
    with (HERE / "plan.json").open("x") as f:
        f.write(dump(manifest()))
