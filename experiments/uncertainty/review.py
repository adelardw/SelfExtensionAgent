"""Re-evaluate frozen outputs without inference. Strictly post-hoc diagnostics."""

import asyncio
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.collective_runtime import audit as archive
from experiments.field_trial.checks import copy_deps, grade

from . import replay
from .run import BASE, CASES, ROOT, audit, run


def frozen():
    current = run.core.source_hashes()
    original = archive.version(current, "../uncertainty/cloud_original")
    run.demand(
        run.core.fingerprint(original) == run.read(ROOT / "manifest.json")["sources"],
        "runtime delta",
    )
    return original


def check():
    with patch.object(run.core, "source_hashes", return_value=frozen()):
        return audit()


def inputs():
    for panel in (*replay.PANELS, None):
        folder, cases = (ROOT, CASES) if panel is None else (panel.ROOT, panel.CASES)
        for name, c in cases.items():
            if c.domain != "ml" or not replay.crosscheck.panel(c.goal(), c.public):
                continue
            for path in sorted(folder.glob(f"{name}-*-*.json")):
                raw = run.read(path)
                if raw["public"]:
                    yield ("cloud" if panel is None else "archive"), c, raw


async def review(runtime):
    run.demand(run.core.inspect()["status"] == "verified", "integrity")
    source = run.core.fingerprint(run.core.source_hashes())
    trials = {}
    rows = []
    for group, c, raw in inputs():
        key = run.core.fingerprint(raw)
        run.demand(key not in trials, "duplicate")
        result, row = await replay.numeric_trial(c, raw["answer"], runtime)
        trials[key] = (c, result)
        rows.append(
            {"group": group, "case": raw["case"], "arm": raw["arm"], "hash": key, **row}
        )
        if len(rows) % 10 == 0:
            print(len(rows), flush=True)
    run.demand(
        source == run.core.fingerprint(run.core.source_hashes()), "runtime changed"
    )
    decisions = {
        "source": source,
        "rows": rows,
        "script": run.core.fingerprint(Path(__file__).read_text()),
    }
    run.core.freeze(BASE / "review-decisions.json", decisions)
    check()
    replay.audit.check()
    replay.audit.holdout_check()
    replay.audit.numeric_check()
    labels = {
        r["hash"]: r["grade"]
        for root in [*(p.ROOT for p in replay.PANELS), ROOT]
        for r in run.read(root / "scores.json")["rows"]
    }
    results = []
    for row in rows:
        key = row["hash"]
        c, code = trials[key]
        after = (
            (await grade(c, code, True, runtime))["ok"]
            if row["changed"]
            else labels[key]
        )
        results.append(
            {"hash": key, "group": row["group"], "before": labels[key], "after": after}
        )
    run.core.freeze(
        BASE / "review.json",
        {"results": results, "decisions": run.core.fingerprint(decisions)},
    )
    print(Counter((z["group"], z["before"], z["after"]) for z in results))


async def main():
    with TemporaryDirectory() as d:
        runtime = Path(d).resolve()
        copy_deps(runtime)
        await review(runtime)


if __name__ == "__main__":
    asyncio.run(main())
