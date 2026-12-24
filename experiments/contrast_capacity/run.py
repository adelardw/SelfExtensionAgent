"""Sensitivity on all G initial states, with a higher per-call output limit."""

import asyncio
import json
import random
import sys
from pathlib import Path
from unittest.mock import patch

from experiments.contrast_followup import run as g

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
f = g.f
d = g.d
original_config = f.config
CAP = g.CAP


def config(m, arm):
    c = original_config(m, arm)
    c["max_output_tokens"] = 3000
    return c


def manifest(data):
    before = json.loads((g.HERE / "plan.json").read_bytes())
    d.score.require_integrity()
    if before["runtime"] != d.F(d.base.core.source_hashes()):
        raise ValueError("runtime")
    for root in (g.HERE, g.BASE, f.E, d.HERE):
        for name, h in json.loads((root / "plan.json").read_bytes())["files"].items():
            if d.g.sha((HERE.parent / name).read_bytes()) != h:
                raise ValueError(name)
    if before["data"] != {f"{k}-{m}": d.F(v) for (k, m), v in data.items()}:
        raise ValueError("inputs")
    cfg = {m: {a: config(m, a) for a in g.ARMS} for m in d.g.MODELS}
    for m in d.g.MODELS:
        for a in g.ARMS:
            if cfg[m][a] != {**before["config"][m][a], "max_output_tokens": 3000}:
                raise ValueError("arm drift")
    keys = sorted(data)
    rng = random.Random(274915)
    rng.shuffle(keys)
    files = [
        HERE / "run.py",
        HERE / "protocol.md",
        g.HERE / "plan.json",
        g.HERE / "seal.json",
    ]
    return {
        **before,
        "config": cfg,
        "jobs": [[k, m, a] for k, m in keys for a in rng.sample(g.ARMS, 2)],
        "files": {
            str(p.relative_to(HERE.parent)): d.g.sha(p.read_bytes()) for p in files
        },
    }


def seal(data):
    if manifest(data) != json.loads((HERE / "plan.json").read_bytes()):
        raise ValueError("manifest")
    out = {}
    for (k, m), item in data.items():
        for arm in g.ARMS:
            key = f"{k}-{m}-{arm}"
            raw = (RUNS / (key + ".json")).read_bytes()
            row = json.loads(raw)
            if row["job"] != [k, m, arm] or row["seed"] != d.F(item["seeds"][m]):
                raise ValueError(key)
            out[key] = d.g.sha(raw)
    if set(out) != {p.stem for p in RUNS.glob("*.json")}:
        raise ValueError("excess")
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode in {"lock", "dry", "live"}:
        with patch.multiple(
            f,
            HERE=HERE,
            RUNS=RUNS,
            items=g.items,
            manifest=manifest,
            CAP=CAP,
            config=config,
        ):
            asyncio.run(f.main(mode))
    elif mode == "seal":
        d.g.write(HERE / "seal.json", seal(dict(g.items())))
    elif mode == "grade":
        with patch.multiple(g.audit, HERE=HERE, RUNS=RUNS, pool=g.cases, seal=seal):
            asyncio.run(g.audit.audit(dict(g.items())))
    else:
        raise ValueError("mode")
