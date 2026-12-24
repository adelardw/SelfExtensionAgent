"""Mechanism test only. Known mutation inverses must never reach live workers."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from src.harness.branch_archive import Archive
from src.harness.failure_feedback import Feedback
from src.harness.repair_ledger import measurement

from .run import inputs, trial


async def controls(root):
    outcomes = {}
    for name, c in trial.CASES.items():
        if c.domain == "lean":
            continue
        _, original, broken, _ = c.parts()

        async def test(body, full=False, case=c):
            return await trial.grade(case, body, root, full)

        baseline = measurement(await test(broken))
        if not baseline or not baseline.failed:
            raise ValueError(name)
        s = SimpleNamespace(
            checks=["public"],
            repair_ledger=True,
            joint=SimpleNamespace(archive=Archive()),
            record=lambda *a, **kw: None,
        )
        f = Feedback(s, SimpleNamespace(old=broken))
        f.allowed = lambda actor: actor in ("a", "b")
        f.ledger.baseline["public"] = baseline
        patches = []
        for actor, (a, b) in zip(("a", "b"), c.mutation, strict=True):
            # Leave exactly one defect in the trusted original.
            patch = original.replace(a, b, 1)
            f.screen(actor, patch, "public", await test(patch))
            patches.append(patch)
        front = f.archive.front(f.ledger, "public", f.allowed)
        candidate = next(
            (v for v, method, _ in f.combinations(patches[0]) if method == "combine"),
            None,
        )
        outcomes[name] = {
            "broken_failures": len(baseline.failed),
            "deltas": [f.ledger.delta(p, "public") for p in patches],
            "frontier": len(front),
            "complementary": bool(
                f.archive.cross(f.ledger, "public", patches[0], f.allowed)
            ),
            "composed": candidate is not None,
            "verified": bool(candidate and (await test(candidate, True))["ok"]),
        }
    return outcomes


async def main():
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        result = {}
        with trial.inputs(), trial.d.study():
            result["first"] = await controls(root)
        with inputs(), trial.inputs(), trial.d.study():
            result["second"] = await controls(root)
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    asyncio.run(main())
