"""Descriptive analysis only. Pool checked generations across arms, never across tasks."""

import asyncio
from collections import Counter
from types import SimpleNamespace

from src.harness.contracts import Evidence
from src.harness.inquiry import Inquiry
from src.harness.recursive import Candidate

from .run import MODELS, ROOT, compile_laws, engine, fingerprint, probe, read, suite


async def main():
    report = []
    for root in (ROOT.parent / "probe_swarm", ROOT.parent / "probe_swarm/next", ROOT):
        manifest = read(root / "manifest.json")
        for model in MODELS:
            for case, task in manifest["tasks"].items():
                laws = compile_laws(task["goal"])
                if not laws:
                    continue
                run = read(root / model / (case + ".selection.json"))
                pool = []
                # Keep first occurrence in arm order; never use hidden grades.
                keys = dict.fromkeys(
                    k for arm in manifest["arms"] for k in run["arms"][arm]["checks"]
                )
                for key in keys:
                    r = run["reports"].get(key)
                    if not r:
                        continue
                    src = run["artifacts"][key]
                    assert fingerprint(src) == key
                    if suite.evaluate.validate(
                        SimpleNamespace(case=case, domain=task["domain"]), src
                    ):
                        continue
                    pool.append(
                        Evidence(
                            Candidate("archive", src, False),
                            frozenset(r["passed"]),
                            frozenset(r["failed"]),
                        )
                    )
                events = []
                inquiry = Inquiry(laws, probe, events)
                if len(pool) >= 2:
                    for _ in range(2):
                        await inquiry.decide(pool[0], pool[1:], lambda: True)
                report.append(
                    {
                        "batch": root.name,
                        "case": case,
                        "model": model,
                        "eligible_sources": len(pool),
                        "events": events,
                    }
                )
    engine.freeze(ROOT / "replay.json", report)
    events = [e for r in report for e in r["events"]]
    print(
        len(report),
        sum(bool(r["events"]) for r in report),
        Counter(e["gap"] for e in events),
        sum(e.get("separated", 0) > 0 for e in events),
    )


if __name__ == "__main__":
    asyncio.run(main())
