"""One eligible declaration per List file, including unchanged proposals."""

import argparse
import asyncio
import json
import re
from types import SimpleNamespace
from unittest.mock import patch

from experiments.decision_trial import lean_panel as lp
from src.harness.coevolution import Joint
from src.harness.failure_feedback import Feedback

from .run import HERE, digest

OUT = HERE / "lists"


def items():
    directory = lp.sources.tree("lean") / "src/Init/Data/List"
    for path in sorted(directory.glob("*.lean")):
        text = path.read_text()
        pool = []
        for match in lp.DECL.finditer(text):
            prefix = text[: match.start()]
            if prefix.count("namespace List\n") != 1 or "end List\n" in prefix:
                continue
            chunk = re.match(r"(?:  [^\n]*\n)+", text[match.end() :])
            if not chunk:
                continue
            right = text[match.end() + len(chunk[0]) :]
            if right.lstrip("\n").startswith((" ", "|")):
                continue
            region = lp.Region("Masked.lean", match[0], lp.MASK.rstrip(), "  ")
            old = match[0] + region.old
            proposals = {}
            for arm, flag in (("current", False), ("structural", True)):
                cfg = {"swarm_diversity": True, "swarm_structural_proof": flag}
                state = SimpleNamespace(
                    o=SimpleNamespace(harness=SimpleNamespace(config=cfg)),
                    before=prefix + old,
                    old=old,
                )
                state.joint = Joint(state)
                proposals[arm] = [
                    s.removeprefix(match[0]) + "\n"
                    for s, _, _ in Feedback(state, region).tactics()
                ][:3]
            if all(proposals.values()):
                pool.append(
                    ("List." + match[1], prefix + match[0], chunk[0], right, proposals)
                )
        if pool:
            yield "List/" + path.stem, min(pool, key=lambda p: lp.F(p[0]))


def plan():
    return {
        "script": digest(SCRIPT),
        "kernel": lp.F(lp.core.source_hashes()),
        "selection": "Minimum SHA of theorem name in each List file with a complete ordinary declaration. No conditioning on proposal change. Require original passes and masked fails. List namespace disjoint from prior 59, some files in other historical studies.",
        "tasks": {
            k: [row[0], lp.F(row), row[4]["current"] != row[4]["structural"]]
            for k, row in items()
        },
    }


SCRIPT = HERE / "list_trial.py"
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    file = OUT / "plan.json"
    if not args.run:
        lp.core.freeze(file, plan())
    else:
        if plan() != json.loads(file.read_text()):
            raise ValueError("protocol changed")
        with patch.object(lp, "panel", items), patch.object(lp, "HERE", OUT):
            asyncio.run(lp.run())
