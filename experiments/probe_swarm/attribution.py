"""Post-selection counterfactual checks. No inference and no effect on picks."""

import asyncio

from src.harness.contracts import assemble

from .next.run import MODELS, ROOT, projects, run
from .run import contract, engine, goals, grade, local_proof, read


async def audit():
    # Require all selections to be locked before any ablations.
    assert (ROOT / "scores.json").exists()
    out = {}
    with projects.fixtures():
        for case in projects.PROOFS:
            t = contract(case)
            parts = goals(t["goal"])
            fallback = local_proof(parts, t["reference"])
            row = {"fallback_only": (await grade(case, fallback, False))["ok"]}
            for model in MODELS:
                saved = read(ROOT / model / (case + ".selection.json"))
                arm = saved["arms"]["swarm_checked"]
                join = next(
                    (
                        e
                        for e in arm["events"]
                        if e["kind"] == "assemble" and e["digest"] == arm["pick"]
                    ),
                    None,
                )
                if join and len(join["actors"]) == len(parts):
                    workers = [
                        run.indent_proof(
                            read(
                                ROOT / model / (arm["used"][int(actor[1:])] + ".json")
                            )["source"]
                        )
                        for actor in join["actors"]
                    ]
                    row[model] = {
                        "workers_only": (await grade(case, assemble(workers), False))[
                            "ok"
                        ]
                    }
            out[case] = row
    print(out)
    engine.freeze(ROOT / "attribution.json", out)


if __name__ == "__main__":
    asyncio.run(audit())
