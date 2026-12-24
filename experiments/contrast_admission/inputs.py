"""Public failure states from E. No access to grades or later replies."""

import json
from pathlib import Path
from experiments.contrast_peer.cohort import HERE as E
from experiments.contrast_repair import run as d

HERE = Path(__file__).resolve().parent


def items():
    panels = json.loads((E / "public.json").read_bytes())
    for k, item in panels.items():
        for m in d.g.MODELS:
            id = f"{k}-{m}"
            gate = json.loads((E / "blocks" / (id + ".gate")).read_bytes())
            if not gate["requests"]:
                continue
            call = E / "calls" / (id + "-" + gate["seed"] + ".json")
            source = json.loads(call.read_bytes())["source"]
            yield (k, m), dict(**item, seeds={m: source}, passed={m: gate["passed"]})
