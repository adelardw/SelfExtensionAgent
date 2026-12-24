"""Post-hoc local recovery. Rerun Lean on the original projects without model calls."""

import asyncio

from src.harness.contracts import alternate_proof

from .run import PROOFS, ROOT, contract, engine, fingerprint, grade, source_hashes


async def main():
    report = {}
    for name in PROOFS:
        t = contract(name)
        source = alternate_proof(t["goal"], t["reference"])
        r = await grade(name, source, False)
        print(name, len(source), r["ok"], r["output"][-200:])
        assert r["ok"]
        report[name] = {"source": source, "axioms": r["axioms"]}
    engine.freeze(
        ROOT / "recovery.json", {"core": fingerprint(source_hashes()), "proofs": report}
    )


if __name__ == "__main__":
    asyncio.run(main())
