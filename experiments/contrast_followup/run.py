"""Follow-up uses the same repair arms, pacing, hard checks and auditor as F."""

import asyncio
import json
import random
import sys
from unittest.mock import patch

from experiments.contrast_admission import audit
from experiments.contrast_admission import run as f

from .prepare import HERE, cases, d

BASE = f.HERE
ARMS = ("single", "relay")
RUNS = HERE / "runs"
CAP = 670000000


def items():
    for k, item in json.loads((HERE / "public.json").read_bytes()).items():
        for m in item["roles"]:
            yield (k, m), item


def manifest(data):
    d.score.require_integrity()
    prior = json.loads((BASE / "plan.json").read_bytes())
    for directory in (BASE, f.E, d.HERE):
        for name, h in json.loads((directory / "plan.json").read_bytes())[
            "files"
        ].items():
            if d.g.sha((HERE.parent / name).read_bytes()) != h:
                raise ValueError("input drift")
    runtime = d.F(d.base.core.source_hashes())
    if prior["runtime"] != runtime:
        raise ValueError("runtime")
    rng = random.Random(938101)
    keys = sorted(data)
    rng.shuffle(keys)
    jobs = [[k, m, a] for k, m in keys for a in rng.sample(ARMS, 2)]
    if len(jobs) * 5000000 != CAP:
        raise ValueError("coverage")
    files = [
        HERE / p for p in ("run.py", "prepare.py", "protocol.md", "public.json")
    ] + [BASE / "plan.json"]
    return json.loads(
        json.dumps(
            {
                "jobs": jobs,
                "files": {
                    str(p.relative_to(HERE.parent)): d.g.sha(p.read_bytes())
                    for p in files
                },
                "config": {m: {a: f.config(m, a) for a in ARMS} for m in d.g.MODELS},
                "runtime": runtime,
                "cap": CAP,
                "data": {k + "-" + m: d.F(v) for (k, m), v in data.items()},
            }
        )
    )


def seal(data):
    if manifest(data) != json.loads((HERE / "plan.json").read_bytes()):
        raise ValueError("manifest")
    out = {}
    for (k, m), item in data.items():
        for arm in ARMS:
            key = f"{k}-{m}-{arm}"
            raw = (RUNS / (key + ".json")).read_bytes()
            row = json.loads(raw)
            if row["job"] != [k, m, arm] or row["seed"] != d.F(item["seeds"][m]):
                raise ValueError(key)
            out[key] = d.g.sha(raw)
    if set(out) != {f.stem for f in RUNS.glob("*.json")}:
        raise ValueError("excess")
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode in {"lock", "dry", "live"}:
        with patch.multiple(
            f, HERE=HERE, RUNS=RUNS, items=items, manifest=manifest, CAP=CAP
        ):
            asyncio.run(f.main(mode))
    elif mode == "seal":
        d.g.write(HERE / "seal.json", seal(dict(items())))
    elif mode == "grade":
        with patch.multiple(audit, HERE=HERE, RUNS=RUNS, pool=cases, seal=seal):
            asyncio.run(audit.audit(dict(items())))
    else:
        raise ValueError("mode")
