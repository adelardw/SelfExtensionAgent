"""Exact changes over unions of isolated software probe failures. No model or sandbox."""

import json
from collections import Counter

if __package__:
    from .replicate import ARMS, ROOT, load
else:
    from replicate import ARMS, ROOT, load


def frontier(rows, archive):
    rows = [r for r in rows if r["cohort"] == "transfer" and r["work"]]
    public = Counter(r["arm"] for r in rows)
    checks = [(case, k) for case, tests in archive["tests"].items() for k in tests]
    if len(checks) > 20:
        raise ValueError("Exact subset audit limited to 20 checks")
    inputs = []
    keys = set()
    seen = {}
    for r in rows:
        if r["domain"] != "swe":
            if not r["passed"]:
                raise ValueError(
                    "Non-software failure cannot be explained by these probes"
                )
            continue
        name = f"{r['rep']}-{r['case']}-{r['arm']}"
        keys.add(name)
        verdict = archive["results"][name]
        failed = set(verdict["failed"])
        mask = sum(1 << checks.index((r["case"], j)) for j in failed)
        key = (r["case"], r["sha"])
        if (
            verdict["sha"] != r["sha"]
            or bool(mask) == bool(r["passed"])
            or seen.setdefault(key, mask) != mask
        ):
            raise ValueError("Probe mismatch")
        if mask:
            inputs.append((r["arm"], mask))
    if keys != set(archive["results"]):
        raise ValueError("Unmatched probe record")
    arms = ARMS[:-1]
    result = {
        a: {
            "counts": Counter(),
            "max_loss": [0] * (len(checks) + 1),
            "min_loss": [0] * (len(checks) + 1),
            "reversal": None,
        }
        for a in arms
    }
    for subset in range(1 << len(checks)):
        n = subset.bit_count()
        # A file is rejected only once, even if several checks fail.
        hits = Counter(a for a, mask in inputs if mask & subset)
        for a in arms:
            loss = hits["evolved"] - hits[a]
            gap = public["evolved"] - public[a] - loss
            t = result[a]
            t["counts"][str(gap)] += 1
            t["max_loss"][n] = max(t["max_loss"][n], loss)
            t["min_loss"][n] = min(t["min_loss"][n], loss)
            if gap < 0 and (t["reversal"] is None or n < len(t["reversal"])):
                t["reversal"] = [
                    list(pair) for j, pair in enumerate(checks) if subset & (1 << j)
                ]
    for a, t in result.items():
        d = public["evolved"] - public[a]
        t["lower"] = [d - max(t["max_loss"][: i + 1]) for i in range(len(checks) + 1)]
        t["upper"] = [d - min(t["min_loss"][: i + 1]) for i in range(len(checks) + 1)]
        del t["max_loss"], t["min_loss"]
    return result


def main():
    report = frontier(load(), json.loads((ROOT / "probes.json").read_bytes()))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
