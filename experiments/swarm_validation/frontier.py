"""One-cycle issue tool. No access to solution witnesses, no future search."""

from functools import lru_cache
from itertools import combinations

from .tasks import check, replay


def frontier(task, prefix):
    rows = task["rows"]
    width = task["width"]
    end = task["deadline"]
    now = len(prefix)
    times = [-1] * len(rows)
    for cycle, ids in enumerate(prefix):
        for i in ids:
            times[i] = cycle

    @lru_cache(None)
    def latest(i):
        return (
            min([end] + [latest(j) for j, row in enumerate(rows) if i in row[2]])
            - rows[i][1]
        )

    todo = [i for i, t in enumerate(times) if t == -1]
    if not todo:
        if not replay(task, times) or check(task, times):
            raise ValueError("Invalid closed prefix")
        return times, []
    ready = [
        i for i in todo if all(0 <= times[j] <= now - rows[j][1] for j in rows[i][2])
    ]
    must = {i for i in todo if latest(i) <= now}
    options = []
    if not any(latest(i) < now for i in todo):
        for combo in combinations(ready, width):
            if must.issubset(combo) and len({rows[i][0] for i in combo}) == width:
                options.append(combo)
    return None, options
