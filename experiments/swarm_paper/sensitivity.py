"""Exact sensitivity of a fixed archive to task-wise, monotone verifier changes.

Independent of any LLM and any repository modules. The unit of change is a task.
A refinement rejects a subset of previously accepted file hashes in that task.
"""

from collections import Counter, defaultdict
from itertools import accumulate


def costs(rows, left, right, field="passed"):
    if left == right:
        raise ValueError("Compare distinct arms")
    weights = defaultdict(Counter)
    verdicts = {}
    seen = set()
    for r in rows:
        key = (r["case"], r["rep"], r["arm"])
        if key in seen:
            raise ValueError("Duplicate run")
        seen.add(key)
        if r["arm"] not in (left, right):
            continue
        counter = weights[r["case"]]
        # Only equivalent checker inputs share verdicts. Successful completion
        # and public admission are separate gates, fixed throughout this audit.
        if r["status"] != "done" or not r["public"]:
            if r[field]:
                raise ValueError("Credited without completion or public acceptance")
            continue
        artifact = (r["case"], r["sha"])
        if verdicts.setdefault(artifact, r[field]) != r[field]:
            raise ValueError("Inconsistent grades on identical files")
        if r[field]:
            counter[r["sha"]] += 1 if r["arm"] == left else -1
    if not weights or any(
        (t, i, opponent) not in seen
        for t, i, a in seen
        if a in (left, right)
        for opponent in (left, right)
    ):
        raise ValueError("Incomplete pairs")
    return {t: dict(c) for t, c in sorted(weights.items())}


def profile(weights):
    """Lower and upper attainable aggregate margins at each task budget."""
    gap = sum(sum(d.values()) for d in weights.values())

    def ordering(sign):
        value = {
            t: sum(max(0, sign * v) for v in m.values()) for t, m in weights.items()
        }
        return sorted(value.items(), key=lambda x: (-x[1], x[0]))

    down, up = ordering(1), ordering(-1)
    lower = [gap - d for d in accumulate((n for _, n in down), initial=0)]
    upper = [gap + d for d in accumulate((n for _, n in up), initial=0)]
    first = next((k for k, g in enumerate(lower) if g <= 0), None)
    reversal = next((k for k, g in enumerate(lower) if g < 0), None)
    return {
        "gap": gap,
        "lower": lower,
        "upper": upper,
        "losses": [[t, n] for t, n in down],
        "erase": first,
        "reverse": reversal,
        "witness": {
            t: [h for h, v in weights[t].items() if v > 0] for t, _ in down[:first]
        },
    }


def certified_shift(rows, left, right, before, after):
    """Check that the actual stricter grading lies in the abstract interval."""
    data = costs(rows, left, right, before)
    later = costs(rows, left, right, after)
    if any(r[after] and not r[before] for r in rows):
        raise ValueError("Non-monotone audit")
    changed = sorted(
        {r["case"] for r in rows if r["arm"] in (left, right) and r[before] != r[after]}
    )
    bounds = profile(data)
    new_gap = profile(later)["gap"]
    if not bounds["lower"][len(changed)] <= new_gap <= bounds["upper"][len(changed)]:
        raise ValueError("Unattainable shift")
    return {"before": bounds, "after": new_gap, "changed": changed}
