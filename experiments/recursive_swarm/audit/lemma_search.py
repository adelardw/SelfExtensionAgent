"""Exploratory retrieval of checked Lean proposals without a solution database."""

from itertools import islice

from src.harness.lemma_search import plans


async def run():
    import json

    from ..run import PROOFS, ROOT, engine, fixtures, suite

    results = {}
    with fixtures():
        for case in PROOFS:
            task = json.loads((ROOT / "manifest.json").read_text())["tasks"][case]
            trials = []
            for body in islice(plans(task["goal"], task["reference"]), 4):
                result = await suite.grade(case, body, True)
                print(
                    case,
                    result["ok"],
                    body,
                    result["output"][-280:] if not result["ok"] else result["axioms"],
                )
                trials.append(
                    {"body": body, "ok": result["ok"], "axioms": result.get("axioms")}
                )
                if result["ok"]:
                    break
            results[case] = trials
    if all(any(v["ok"] for v in rows) for rows in results.values()):
        engine.freeze(ROOT / "audit" / "lemmas.json", results)


if __name__ == "__main__":
    import asyncio

    asyncio.run(run())
