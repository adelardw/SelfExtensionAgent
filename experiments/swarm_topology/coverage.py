"""Offline diagnostic. How many label files are reachable before a decision call?"""

import json
from collections import Counter

from experiments.potential_workers.localize import corpus, scheduler

from .trial import PLAN


def measure():
    panel = {r["id"]: r for r in json.loads(PLAN.read_bytes())}
    stats = {k: Counter() for k in ("panel", "rest")}
    seen = set()
    for project in ("pandas", "sympy"):
        docs, queries, *_ = corpus(project)
        rank = scheduler(docs)
        for qid, goal, target, _ in queries:
            ordered = rank(goal)
            if qid in panel:
                seen.add(qid)
                row = panel[qid]
                if (goal, target, ordered[0]) != (
                    row["goal"], row["reference"], row["options"][0][0]
                ):
                    raise ValueError("Panel or local rank mismatch")
            bucket = stats["panel" if qid in panel else "rest"]
            bucket["queries"] += 1
            for k in (1, 3, 5, 10, 20):
                bucket[f"at_{k}"] += int(target in ordered[:k])
    if seen != panel.keys():
        raise ValueError("Missing comparisons")
    return stats


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2, sort_keys=True))
