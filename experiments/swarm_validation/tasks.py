"""Finite issue scheduling. All solvers receive only the public instance."""

import random
from collections import Counter

# seed, issue width, deadline, number of extra ports, random precedence density
SPECS = {
    "tiny1": (787, 2, 2, 0, 0.35),
    "tiny2": (109, 2, 3, 1, 0.50),
    "ports1": (307, 2, 4, 1, 0.45),
    "ports2": (991, 2, 5, 1, 0.35),
    "pipeline1": (419, 3, 5, 1, 0.34),
    "pipeline2": (173, 3, 6, 2, 0.28),
    "pipeline3": (641, 3, 7, 1, 0.22),
    "pipeline4": (1181, 4, 8, 2, 0.16),
}
SYSTEM = """Find an optimal schedule. Call submit exactly once per turn with starts in original row order, no prose.
Rows indexed from 0 are [port,latency,list of predecessor indices]. Time starts at 0.
At most width rows may start each cycle, at most one start per port per cycle.
Ports are pipelined. Each predecessor must finish by the start of its consumer.
Every row must finish by deadline. Finish = start + latency. A feasible solution exists.
Verifier check 0 is shape. Then checks 1..n are per-row (deadlines and predecessors).
Remaining checks are per cycle for port collisions and total width. Use feedback if present."""


def build(name):
    seed, width, deadline, slack, density = SPECS[name]
    rng = random.Random(seed)
    n = width * deadline
    order = list(range(n))
    rng.shuffle(order)
    rows, witness = [None] * n, [None] * n
    for t in range(deadline):
        ports = rng.sample(range(width + slack), width)
        for k, port in enumerate(ports):
            i = order[t * width + k]
            eligible = [j for j in order[: t * width] if witness[j] + rows[j][1] <= t]
            deps = sorted(j for j in eligible if rng.random() < density)
            latency = (
                2
                if t + 1 < deadline and k and deadline > 4 and rng.random() < 0.4
                else 1
            )
            rows[i], witness[i] = [port, latency, deps], t
    return {"width": width, "deadline": deadline, "rows": rows}, witness


def check(task, starts):
    """Fixed labels. Report all violated constraints, including regressions."""
    rows, end = task["rows"], task["deadline"]
    n = len(rows)
    if (
        type(starts) is not list
        or len(starts) != n
        or any(type(t) is not int or t < 0 or t >= end for t in starts)
    ):
        return dict.fromkeys(range(1 + n + end), f"Need {n} integers in [0,{end - 1}]")
    bad = {}
    for i, (_, lat, deps) in enumerate(rows):
        if starts[i] + lat > end:
            bad[i + 1] = f"row {i} finishes too late"
        for j in deps:
            if starts[j] + rows[j][1] > starts[i]:
                bad[i + 1] = f"row {i} starts before {j} finishes"
                break
    for t in range(end):
        ids = [i for i, v in enumerate(starts) if v == t]
        used = Counter(rows[i][0] for i in ids)
        if len(ids) > task["width"] or max(used.values(), default=0) > 1:
            bad[1 + n + t] = f"cycle {t} conflicts {ids}"
    return bad


def replay(task, starts):
    """Independent cycle simulator. Saturating width*deadline certifies optimality."""
    rows = task["rows"]
    if (
        type(starts) is not list
        or len(starts) != len(rows)
        or any(type(t) is not int for t in starts)
    ):
        return False
    completed, pending = set(), {}
    for cycle in range(task["deadline"]):
        completed.update(pending.pop(cycle, []))
        ports = set()
        for i, (port, latency, deps) in enumerate(rows):
            if starts[i] != cycle:
                continue
            if port in ports or not completed.issuperset(deps):
                return False
            ports.add(port)
            pending.setdefault(cycle + latency, []).append(i)
        if len(ports) != task["width"]:
            return False
    completed.update(pending.pop(task["deadline"], []))
    return len(completed) == len(rows)
