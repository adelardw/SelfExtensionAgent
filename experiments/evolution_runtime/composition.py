"""Post hoc diagnostic on integer puzzles. No remote calls or generated code."""

import itertools
import json
from pathlib import Path

from .live import exact, puzzle, value


def evaluate(rows):
    if [r["i"] for r in rows] != list(range(12)):
        raise ValueError("Incomplete panel")
    totals = {}
    for i, r in enumerate(rows):
        jobs = puzzle(i)
        optimum = exact(jobs)
        assert optimum == r["optimum"]
        draft = []
        for j in sorted(range(len(jobs)), key=lambda j: -jobs[j][2]):
            if value(jobs, draft + [j]) >= 0:
                draft.append(j)
        assert value(jobs, draft) == r["draft"]
        a, b = r["answers"]
        assert [int(value(jobs, x) == optimum) for x in (a, b)] == [r["a"], r["b"]]

        def compose(*parts, jobs=jobs):
            # Same bounded search for all candidate sources. The grader's
            # optimum never enters candidate generation or selection.
            offered = sorted({x for p in parts for x in p if 0 <= x < len(jobs)})
            return max(
                value(jobs, x)
                for k in range(len(offered) + 1)
                for x in itertools.combinations(offered, k)
            )

        pool = set(draft) | set(a) | set(b)
        control = [j for j in range(len(jobs)) if j not in draft][
            : len(pool) - len(draft)
        ]
        variants = {
            "draft": value(jobs, draft),
            "repair": value(jobs, a),
            "independent": value(jobs, b),
            "best_model": max(value(jobs, x) for x in (a, b)),
            "keep_draft": max(value(jobs, x) for x in (draft, a, b)),
            "compose": compose(draft, a, b),
            "same_size_index_control": compose(draft, control),
        }
        for method, v in variants.items():
            totals[method] = totals.get(method, 0) + int(v == optimum)
    return totals


if __name__ == "__main__":
    log = Path(__file__).with_name("live.jsonl")
    print(
        json.dumps(
            evaluate([json.loads(r) for r in log.read_text().splitlines()[:-1]]),
            indent=2,
        )
    )
