"""Diagnostic only. Rescore fixed first-wave fragments, with no new draws."""

import asyncio

from src.harness.contracts import discover, graft, normalize

from ..audit import archived
from ..run import CASES, MODELS, PROOFS, ROOT, engine, fingerprint, grade, read


async def run():
    tasks = archived()
    results = []
    for m in MODELS:
        for case in CASES:
            if case in PROOFS:
                continue
            data = read(ROOT / m / (case + ".selection.json"))
            arm = data["arms"]["contracts"]
            group = next((e for e in arm["events"] if e["kind"] == "wave"), None)
            if not group or not group["units"]:
                continue
            code = [read(ROOT / m / (ref + ".json"))["source"] for ref in arm["used"]]
            seed, units = discover(code[0], tasks[case]["goal"])
            by_name = {u.name: u for u in units}
            patches = []
            assembled = seed
            for name, text in zip(group["units"], code[1:], strict=False):
                patch = normalize(text, by_name[name])
                if result := graft(assembled, patch, name):
                    assembled = result
                    patches.append((name, patch))
            seen = set()
            choice = None
            for candidate in [assembled] + [graft(seed, p, n) for n, p in patches]:
                if not candidate or candidate == seed or candidate in seen:
                    continue
                seen.add(candidate)
                if (await grade(case, candidate))["ok"]:
                    choice = candidate
                    break
            passed = bool(choice and (await grade(case, choice, False))["ok"])
            results.append(
                {
                    "model": m,
                    "case": case,
                    "grafts": len(patches),
                    "checks": len(seen),
                    "pass": passed,
                    "pick": fingerprint(choice) if choice else None,
                    "original_joins": sum(
                        e["kind"] == "assemble" for e in arm["events"][:3]
                    ),
                }
            )
    engine.freeze(ROOT / "revised" / "fixed_pool.json", results)
    print(results)


if __name__ == "__main__":
    asyncio.run(run())
