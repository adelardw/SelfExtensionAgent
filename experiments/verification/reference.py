"""Exploratory post-pilot evaluation of memory admission. No new generations."""

import asyncio
import random
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS

from experiments.field_trial.checks import copy_deps
from src.harness.verification import Reference, Verification, eligible

from . import audit
from .controls import CONTROL

ROOT = audit.ROOT


def fixtures():
    """Independent small examples. Neither hidden tests nor model outputs are inputs."""
    rng = random.Random(33171)
    pairs = []
    intervals = []
    windows = []
    ranks = []
    projection = []
    weighted = []
    for n in range(1, 13):
        left = rng.choices([None, 1, 2, "foo", 5], k=n)
        right = rng.choices([None, 2, 5, 1, "bar"], k=n + 2)
        available = list(range(len(right)))
        unpaired = []
        for i, k in enumerate(left):
            j = next((j for j in available if right[j] == k), None)
            if j is None:
                unpaired.append(i)
            else:
                available.remove(j)
        pairs.append(([left, right], [unpaired, available]))

        iv = [sorted(rng.choices(range(-5, 6), k=2)) for _ in range(n)]
        k = 1 + n % 3
        target = []
        for i in range(-5, 6):
            if sum(a <= i < b for a, b in iv) >= k:
                if target and target[-1][1] == i:
                    target[-1][1] += 1
                else:
                    target.append([i, i + 1])
        intervals.append(([iv, k], target))

        values = rng.choices(range(-3, 4), k=n)
        indices = []
        for i in range(n):
            recent = values[max(i - k + 1, 0) : i + 1][::-1]
            indices.append(i - recent.index(max(recent)))
        windows.append(([values, k], indices))
        ranks.append(
            (
                [values],
                [
                    (sum(x < v for x in values) + values.count(v) / 2) / n
                    for v in values
                ],
            )
        )

        # Bisection instead of the sorting algorithm in the positive control.
        x = [rng.uniform(-1, 1) for _ in range(n)]
        lo, hi = min(x) - 1, max(x)
        for _ in range(60):
            mid = (lo + hi) / 2
            if sum(max(0, v - mid) for v in x) > 1:
                lo = mid
            else:
                hi = mid
        projection.append(([x], [max(0, v - hi) for v in x]))

        rows = [rng.choices(range(-7, 8), k=4) for _ in range(n)]
        w = rng.choices(range(4), k=4) if n % 4 else [0] * 4
        stats = []
        for row in rows:
            data = [x for x, t in zip(row, w, strict=True) for _ in range(t)]
            avg = sum(data) / max(1, len(data))
            stats.append([avg, sum((x - avg) ** 2 for x in data) / max(1, len(data))])
        weighted.append(([rows, w], stats))
    return {
        "multidiff": Reference("unmatched", tuple(pairs), iterators=(0, 1)),
        "interval_union": Reference("segments", tuple(intervals), iterators=(0,)),
        "window": Reference("peaks", tuple(windows), iterators=(0,), collect=True),
        "midrank": Reference("percentiles", tuple(ranks), arrays=(0,), tolerance=1e-7),
        "weighted_rows": Reference(
            "stats", tuple(weighted), arrays=(0, 1), tolerance=1e-7
        ),
        "projection": Reference(
            "project", tuple(projection), arrays=(0,), tolerance=1e-6
        ),
    }


async def evaluate(reference, source, ml):
    digest = sha256(source.encode()).hexdigest()
    stats = {}
    ws = NS(revision=1, repair_references={"solution.py": reference})
    if ml:
        ws.prepare_probe_dependencies = copy_deps
    v = Verification()
    search = NS(
        o=NS(
            control=NS(
                version=lambda: 0,
                pause=False,
                expired=lambda: False,
                is_cancelled=lambda _: False,
                deadline_at=None,
            ),
            ws=ws,
        ),
        verification=v,
        contract=("solution.py", "", {"public"}, ()),
        router=NS(pending=(digest, "candidate"), attempts=[NS(winners={"candidate"})]),
        record=lambda kind, **fields: stats.update(fields),
    )
    await v.calibrate(search, source, (), None)
    return {**stats, "credit": eligible(search, "solution.py", digest)}


async def main():
    core = audit.core
    audit.demand(core.inspect()["status"] == "verified", "integrity")
    refs = fixtures()
    for name, ref in refs.items():
        ml = audit.run.CASES[name].domain == "ml"
        pos = await evaluate(ref, CONTROL[name], ml)
        neg = await evaluate(ref, f"def {ref.function}(*a):return []", ml)
        audit.demand(pos["credit"] and not neg["credit"] and neg["available"], name)
    rows = []
    for row, d in audit.audit():
        if row["domain"] == "lean" or not row["public"]:
            continue
        data = await evaluate(refs[row["case"]], d["answer"], row["domain"] == "ml")
        won = any(e["kind"] == "repair-feedback" and e["won"] for e in d["events"])
        if won:
            digest = sha256(d["answer"].encode()).hexdigest()
            audit.demand(
                any(
                    e["kind"] == "selection" and e["selected"] == digest
                    for e in d["events"]
                ),
                "stale",
            )
        rows.append(
            {
                **{k: row[k] for k in ("case", "arm", "model", "hash", "artifact")},
                "won": won,
                **data,
            }
        )
    for subset in [rows, [r for r in rows if r["won"]]]:
        print(len(subset), "rows", sum(r["available"] for r in subset), "available")
        for truth in (True, False):
            group = [r for r in subset if r["artifact"] == truth]
            print(truth, sum(r["credit"] for r in group), "/", len(group))
    core.freeze(
        ROOT / "reference.json",
        {
            "runner": core.fingerprint(Path(__file__).read_text()),
            "sources": core.fingerprint(core.source_hashes()),
            "fixtures": core.fingerprint({k: vars(v) for k, v in refs.items()}),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    asyncio.run(main())
