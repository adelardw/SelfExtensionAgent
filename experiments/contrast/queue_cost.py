"""Study I post hoc. Compare complete trajectories under one shared backlog limit."""

import json
import random

from experiments.contrast_fork.report import ARMS, rows

RESERVE = 32000
LIMITS = (320_000, 640_000, 960_000, 1_280_000)
PERMUTATIONS = 10_000


def load(data):
    ids = sorted((i, m, r) for i, m, a, r in data if a == "A")
    panels = {}
    for arm in ARMS:
        panels[arm] = []
        for i, m, r in ids:
            row = data[i, m, arm, r]
            uncertain = (
                row["interrupted"]
                or row["estimated"]
                or row["failed_requests"]
                or not row["tokens"]
            )
            tokens = RESERVE if uncertain else row["tokens"]
            if not 0 < tokens <= RESERVE:
                raise ValueError("outside request limits")
            panels[arm].append((tokens, row["strict"]))
    if len(data) != len(ids) * len(ARMS):
        raise ValueError("unmatched assignments")
    return panels


def prefix(panel, order, limit):
    debit = hits = completed = 0
    for j in order:
        if debit + RESERVE > limit:
            break
        cost, success = panel[j]
        debit += cost
        hits += success
        completed += 1
    return hits, debit, completed


def simulate(panels, limits=LIMITS, draws=PERMUTATIONS):
    rng = random.Random(74189)
    order = list(range(len(panels["A"])))
    results = {}
    for limit in limits:
        samples = {arm: [] for arm in panels}
        for _ in range(draws):
            rng.shuffle(order)
            for arm, panel in panels.items():
                samples[arm].append(prefix(panel, order, limit))
        averages = {}
        for arm, values in samples.items():
            averages[arm] = {
                name: round(sum(seq) / draws, 4)
                for name, seq in zip(
                    ("hits", "debit", "started"), zip(*values, strict=True), strict=True
                )
            }
        gaps = {}
        for arm in panels:
            if arm == "F":
                continue
            delta = sorted(
                x[0] - y[0] for x, y in zip(samples["F"], samples[arm], strict=True)
            )
            gaps[arm] = {
                "mean": round(sum(delta) / draws, 4),
                "negative": sum(x < 0 for x in delta),
                "zero": delta.count(0),
                "positive": sum(x > 0 for x in delta),
                "order_range": [
                    delta[int(draws * 0.025)],
                    delta[int(draws * 0.975) - 1],
                ],
            }
        results[str(limit)] = {"averages": averages, "F_minus": gaps}
    return results


def build():
    panels = load(rows()[1])
    return {
        "draws": PERMUTATIONS,
        "reserve": RESERVE,
        "charged_tokens": {a: sum(t for t, _ in v) for a, v in panels.items()},
        "results": simulate(panels),
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True, indent=2))
