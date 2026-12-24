"""Freeze independent Swarm draft calls. No test code or oracle is sent."""

import argparse
import asyncio
import json
from pathlib import Path

from experiments.project_compare import run as base
from experiments.project_compare.projects import digest
from experiments.tool_transfer.run import save
from src.coding.swarm_search import RULES, Draft
from src.runtime import run_context
from src.security.integrity import inspect

from .tasks import TASKS

ROOT = Path(__file__).parent
CFG = dict(
    base.COMMON,
    max_cost_usd=0.0015,
    max_total_tokens=9000,
    max_output_tokens=2048,
    temperature=0.55,
)
PROMPT = (
    RULES
    + """ Submit complete Python module answer.py in content. Define only the specified top-level functions with given names and parameters, no annotations, imports at module scope, decorators, classes, helpers, examples or markdown. If needed import standard math, fractions, collections or re within a function. Use Python 3.13. No need for explanations."""
)
ROLES = [
    "Prioritize clarity and simplicity.",
    "Check unusual values and boundary conditions.",
    "Derive invariants, prefer integer arithmetic where applicable.",
    "Use an independent, concise implementation. Inspect iteration order.",
]


def spec():
    return {
        "settings": CFG,
        "prompt": PROMPT,
        "roles": ROLES,
        "tasks": digest((ROOT / "tasks.py").read_bytes()),
        "generator": digest(Path(__file__).read_bytes()),
        "cap_usd": round(len(TASKS) * len(ROLES) * CFG["max_cost_usd"], 6),
    }


async def main(folder, live):
    print("Cap", spec()["cap_usd"], flush=True)
    if not live:
        return
    if inspect()["status"] != "verified":
        raise ValueError("Integrity")
    folder.mkdir(exist_ok=True, parents=True)
    manifest = folder / "generation.json"
    if not manifest.exists():
        save(manifest, spec())
    if json.loads(manifest.read_text()) != json.loads(json.dumps(spec())):
        raise ValueError("Protocol mismatch")
    slots = asyncio.Semaphore(3)
    for case, t in TASKS.items():
        for part in range(0, len(ROLES), 3):

            async def sample(i, case=case, t=t):
                name = f"{case}-{i}"
                file = folder / (name + ".json")
                if file.exists():
                    return
                # One admission per cell, never reissue an interrupted request.
                (folder / (name + ".started")).touch(exist_ok=False)
                with run_context.request_scope(name, "trial"):
                    engine = base.TrialModel(CFG, slots)
                    source = error = ""
                    try:
                        result = await engine(
                            [
                                {"role": "system", "content": PROMPT + " " + ROLES[i]},
                                {"role": "user", "content": t.goal},
                            ],
                            Draft,
                            "low",
                        )
                        source = result.content
                    except (ValueError, RuntimeError) as exc:
                        error = type(exc).__name__
                    usage = engine.usage()
                    save(
                        file,
                        {
                            "case": case,
                            "role": i,
                            "source": source,
                            "sha": digest(source.encode()),
                            "error": error,
                            "usage": {
                                k: usage[k]
                                for k in (
                                    "model",
                                    "tokens",
                                    "tokens_in",
                                    "tokens_out",
                                    "calls",
                                    "cost",
                                    "cost_estimated",
                                    "cached_tokens",
                                )
                            },
                            "problems": engine.problems,
                        },
                    )
                    print(
                        name,
                        len(source),
                        error,
                        usage["tokens"],
                        round(usage["cost"], 7),
                        flush=True,
                    )
                    if any(
                        status in (401, 402, 403, 429, 503)
                        for _, _, status in engine.problems
                    ):
                        raise RuntimeError("Provider not available")

            await asyncio.gather(
                *(sample(i) for i in range(part, min(part + 3, len(ROLES))))
            )
        if not any(
            json.loads((folder / f"{case}-{i}.json").read_text())["source"]
            for i in range(len(ROLES))
        ):
            raise RuntimeError("No valid responses")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(main(args.output, args.live))
