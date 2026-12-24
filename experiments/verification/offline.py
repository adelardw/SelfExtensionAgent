"""Re-evaluate every public success, preserving selection and answer hashes."""

import asyncio
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

from experiments.field_trial.checks import copy_deps, grade
from experiments.repair_routing import run as past
from src.harness.probes import probe
from src.harness.verification import Verification, generate

ROOT = Path(__file__).resolve().parent


async def assess(task, public, source, ml):
    # No hidden script, label, model ID, arm or repair history at decision time.
    laws = generate(task, public)

    async def evaluate(body, panel):
        return await probe(body, panel, prepare=copy_deps if ml else None)

    v = Verification(panel=laws, loaded=True)
    stats = {}

    def record(kind, **fields):
        if kind == "verification-sensitivity":
            stats.update(fields)

    digest = sha256(source.encode()).hexdigest()
    # Ask whether this final artifact *would* qualify if it were the repair winner.
    search = NS(
        o=NS(
            control=NS(
                version=lambda: 0,
                pause=False,
                expired=lambda: False,
                is_cancelled=lambda _: False,
                deadline_at=None,
            ),
            ws=NS(revision=1),
        ),
        contract=("solution.py", task, {"public"}, ()),
        router=NS(pending=(digest, "candidate"), attempts=[NS(winners={"candidate"})]),
        probe_candidate=evaluate,
        record=record,
    )
    report = await v.verify(search, source, "replay")
    if report:
        await v.calibrate(search, source, (laws,), report)
    return {
        "laws": [l.label for l in laws],
        "passed": sorted(report.passed) if report else [],
        "failed": sorted(report.failed) if report else [],
        "inconclusive": sorted(report.inconclusive)
        if report
        else [l.label for l in laws],
        "sensitivity": stats,
        "eligible_proxy": bool(v.receipt),
    }


def summary(rows):
    python = [r for r in rows if r["domain"] != "lean"]
    return {
        "public": len(rows),
        "correct": sum(r["artifact"] for r in rows),
        "errors_caught": sum(bool(r["failed"]) and not r["artifact"] for r in rows),
        "correct_blocked": sum(bool(r["failed"]) and r["artifact"] for r in rows),
        "python": len(python),
        "evaluated": sum(bool(r["passed"] or r["failed"]) for r in python),
        "attempted": sum(r["sensitivity"].get("attempted", 0) for r in python),
        "detected": sum(r["sensitivity"].get("detected", 0) for r in python),
        "additional": sum(r["sensitivity"].get("additional", 0) for r in python),
        "unavailable": sum(r["sensitivity"].get("unavailable", 0) for r in python),
        "qualified": sum(r["eligible_proxy"] for r in python),
        "qualified_correct": sum(r["artifact"] and r["eligible_proxy"] for r in python),
    }


async def main():
    core = past.pilot.core
    assert core.inspect()["status"] == "verified"
    results = {}
    with TemporaryDirectory() as d:
        runtime = Path(d).resolve()
        copy_deps(runtime)
        for group, root in [("primary", past.ROOT), ("replay", past.ROOT / "replay")]:
            rows = []
            for row in json.loads((root / "scores.json").read_bytes())["rows"]:
                if not row["public"]:
                    continue
                case, model, arm = row["case"], row["model"], row["arm"]
                c = past.CASES[case]
                path = root / "runs" / f"{case}-{past.MODELS.index(model)}-{arm}.json"
                run = json.loads(path.read_bytes())
                assert core.fingerprint(run) == row["hash"] and run["public"]
                outcome = await assess(
                    c.goal(), c.public, run["answer"], c.domain == "ml"
                )
                truth = bool((await grade(c, run["answer"], True, runtime))["ok"])
                assert truth == row.get("artifact", truth)
                rows.append(
                    dict(
                        case=case,
                        model=model,
                        arm=arm,
                        hash=row["hash"],
                        domain=c.domain,
                        artifact=truth,
                        **outcome,
                    )
                )
            stats = {
                arm: summary([r for r in rows if r["arm"] == arm])
                for arm in sorted({r["arm"] for r in rows})
            }
            print(group, stats["recursive"], flush=True)
            results[group] = {"totals": stats, "rows": rows}
    core.freeze(
        ROOT / "offline.json",
        dict(
            sources=core.fingerprint(core.source_hashes()),
            runner=core.fingerprint(Path(__file__).read_text()),
            **results,
        ),
    )


if __name__ == "__main__":
    asyncio.run(main())
