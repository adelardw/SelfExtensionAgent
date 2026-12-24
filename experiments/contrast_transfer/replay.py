"""Offline SWE-bench Verified replay. Standard library only."""
import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ("paired_audit/sources.json", "paired_audit/histograms.json",
         "feedback_timing/inputs.json")


def require(ok):
    if not ok:
        raise ValueError("Inconsistent inputs or replay")


def validate(names, base, joint):
    require(names == base["columns"] == joint["names"])
    rows = joint["groups"]
    require(rows.keys() == base["histograms"].keys() and len(rows) == 12)
    require(sum(sum(h) for h in base["histograms"].values()) == 500)
    missing = [0] * 5
    resolved = [0] * 5
    for repo, entries in rows.items():
        counts = [0] * 32
        for y, absent, n in entries:
            require(all(type(v) is int for v in (y, absent, n)))
            require(0 <= y < 32 and 0 <= absent < 32 and not y & absent and n > 0)
            counts[y] += n
            for i in range(5):
                missing[i] += n * (absent >> i & 1)
                resolved[i] += n * (y >> i & 1)
        require(counts == base["histograms"][repo])
    for i, record in enumerate(base["reported"]):
        require((resolved[i], missing[i]) == (record["resolved"], record["no_generation"]))
    return rows


def fit(rows, cols):
    # Greedy new coverage among still-unresolved development issues.
    order = []
    pool = list(rows)
    while len(order) < len(cols):
        i = max((i for i in cols if i not in order),
                key=lambda i: sum(n for y, _, n in pool if y >> i & 1))
        order.append(i)
        pool = [row for row in pool if not row[0] >> i & 1]
    return tuple(order)


def select(order, absent, budget, query):
    """Read availability sequentially. The first ungraded output is final."""
    used = 0
    for visits, i in enumerate(order, 1):
        if absent >> i & 1:
            continue
        if used == budget:
            return i, visits, used, False
        used += 1
        if query(i):
            return i, visits, used, True
    return None, len(order), used, False


def measure(rows, order, budget):
    totals = dict(visits=0, queries=0, confirmed=0, resolved=0, wrong=0, abstain=0)
    for y, absent, n in rows:
        called = []

        def grade(i):
            require(i not in called and not absent >> i & 1 and len(called) < budget)
            called.append(i)
            return y >> i & 1

        chosen, visits, used, confirmed = select(order, absent, budget, grade)
        success = chosen is not None and (y >> chosen & 1)
        require(len(called) == used and (not confirmed or success))
        if budget == len(order):
            hits = [j for j, i in enumerate(order, 1) if y >> i & 1]
            require(visits == min(hits, default=len(order)) and bool(hits) == bool(success))
        totals["visits"] += visits * n
        totals["queries"] += used * n
        totals["confirmed"] += confirmed * n
        totals["resolved"] += success * n
        totals["wrong"] += (chosen is not None and not success) * n
        totals["abstain"] += (chosen is None) * n
    return totals


def fold(train, test, cols):
    order = fit(train, cols)
    k = len(cols)
    curve = [measure(test, order, b) for b in range(k + 1)]
    n = sum(c for _, _, c in test)
    for a, b in zip(curve, curve[1:]):
        require(a["resolved"] == b["confirmed"])
    marginal = sorted(cols, key=lambda i: -sum(n for y, _, n in train if y >> i & 1))
    visits = curve[-1]["visits"]
    random_sum = sum(sum(c * next((j for j, i in enumerate(p, 1) if y >> i & 1), k)
                         for y, _, c in test) for p in permutations(cols))
    return dict(order=order, issues=n, curve=curve, all_visits=k*n,
                direct=sum(c for y, _, c in test if y >> order[0] & 1),
                marginal_order=marginal, marginal_visits=measure(test, marginal, k)["visits"],
                source_visits=measure(test, cols, k)["visits"],
                random_visits_sum=random_sum, fitted_visits=visits)


def study(groups, cols):
    folds = {repo: fold([r for key, rows in groups.items() if key != repo for r in rows],
                        test, cols) for repo, test in groups.items()}
    keys = ("issues", "all_visits", "direct", "marginal_visits", "source_visits", "random_visits_sum",
            "fitted_visits")
    summary = {k: sum(f[k] for f in folds.values()) for k in keys}
    denom = len(list(permutations(cols)))
    summary["random_orders"] = denom
    summary["random_visits"] = summary["random_visits_sum"] / denom
    summary["curve"] = [
        {key: sum(f["curve"][b][key] for f in folds.values()) for key in row}
        for b, row in enumerate(next(iter(folds.values()))["curve"])]
    summary["macro_visits_saved_vs_random"] = round(sum(
        (f["random_visits_sum"] / denom - f["fitted_visits"]) / f["issues"]
        for f in folds.values()) / len(folds), 6)
    return dict(columns=cols, summary=summary, folds=folds)


def build():
    raw = {f: (HERE.parent / f).read_bytes() for f in FILES}
    sources, hist, feedback = map(json.loads, raw.values())
    result = {"sha256": {f: sha256(v).hexdigest() for f, v in raw.items()}}
    for g in ("same", "mixed"):
        groups = validate(sources[g], hist[g], feedback["external"][g])
        result[g] = study(groups, tuple(range(5)))
        if g == "mixed":
            require(sources[g][4] == sources[g][3] + "_tts")
            result["r2e_pair"] = study(groups, (3, 4))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = HERE / "results.json"
    data = build()
    payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if args.write:
        output.write_text(payload)
    require(output.read_text() == payload)
    for key in ("same", "mixed", "r2e_pair"):
        print(key, data[key]["summary"])
