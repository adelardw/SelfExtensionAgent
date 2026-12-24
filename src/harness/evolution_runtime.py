"""Finite search over recovery decisions. No extra inference or code execution.

A row measures a best-of-two portfolio, never the quality of a merged patch.
Only confirmations for the delivered artifact may cross an edit boundary.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re

from src.coding.context import memory_items, memory_update

from .recursive import credit

ACTIONS = ("repair", "independent", "pair")
# Four contexts: simple, several open checks, handoff/stall, both.
# At most two contexts can pay for parallel exploration in this catalogue.
SPACE = tuple(g for g in itertools.product(range(3), repeat=4) if g.count(2) <= 2)
DEFAULT = (0, 2, 1, 2)


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def read(path):
    if path.resolve() != path:
        raise ValueError("unsafe policy store")
    rows = memory_items(path, strict=True)
    if len(rows) > 256 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("invalid portfolio panel")
    for r in rows:
        if (
            set(r) != {"id", "scope", "context", "a", "b"}
            or any(not re.fullmatch("[a-f0-9]{64}", r[k]) for k in ("id", "scope"))
            or any(
                type(r[k]) is not int or r[k] not in allowed
                for k, allowed in (("context", range(4)), ("a", (0, 1)), ("b", (0, 1)))
            )
            or not (r["a"] or r["b"])
        ):
            raise ValueError("invalid portfolio observation")
    return rows


def panel(rows):
    # First coordinate is coverage, second is net of a fixed slot price.
    table = [[[0, 0] for _ in ACTIONS] for _ in range(4)]
    for row in rows:
        a, b = row["a"], row["b"]
        for index, value in enumerate((a, b, max(a, b))):
            cell = table[row["context"]][index]
            cell[0] += value
            cell[1] += 8 * value - (2 if index == 2 else 1)
    return table


def score(table, genome):
    cells = [table[i][action] for i, action in enumerate(genome)]
    return tuple(c[0] for c in cells), sum(c[1] for c in cells)


def improves(table, candidate, base):
    cover, net = score(table, candidate)
    floor, prior = score(table, base)
    return net > prior and all(a >= b for a, b in zip(cover, floor, strict=True))


def evolve(rows):
    """Deterministic mutation/crossover, then an exact audit on the small space."""
    if len(rows) < 6:
        return DEFAULT, "cold", 0
    # Every third distinct task is reserved. This gate is reused, not a test set.
    train = panel([r for i, r in enumerate(rows) if i % 3 != 2])
    gate = panel(rows[2::3])

    def rank(g):
        return (
            -score(train, g)[1],
            sum(a != b for a, b in zip(g, DEFAULT, strict=True)),
            g,
        )

    def feasible(g):
        return g == DEFAULT or improves(train, g, DEFAULT)

    pool = {DEFAULT, (0,) * 4, (1,) * 4}
    for _ in range(2):
        elite = sorted(filter(feasible, pool), key=rank)[:4]
        for x, y in itertools.product(elite, repeat=2):
            for i in range(1, 4):
                pool.add(x[:i] + y[i:])
        for x in elite:
            for i in range(4):
                for a in range(3):
                    pool.add(x[:i] + (a,) + x[i + 1 :])
        pool.intersection_update(SPACE)
    best = min(filter(feasible, pool), key=rank)
    exact = min(filter(feasible, SPACE), key=rank)
    gap = rank(best)[0] - rank(exact)[0]
    winner = exact if gap else best
    if winner == DEFAULT or not improves(gate, winner, DEFAULT):
        return DEFAULT, "baseline", gap
    # A changed locus needs support on BOTH panels, even with coupled constraints.
    if any(
        x != y and not (train[i][2][0] and gate[i][2][0])
        for i, (x, y) in enumerate(zip(winner, DEFAULT, strict=True))
    ):
        return DEFAULT, "unsupported", gap
    return winner, "accepted", gap


class Evolution:
    def __init__(self, router):
        self.router = router
        self.s = router.search
        self.pending = []
        self.local = {}
        self.disabled = set()
        self.active = None

    def store(self):
        if self.router.path and getattr(self.s, "verification", None) is not None:
            return self.router.path.with_name("swarm-evolution.json")

    def suggest(self, anchor, category, retry, values, *, explore=False):
        self.active = None
        context = int(len(self.s.checks) - anchor.checks > 1) + 2 * int(bool(retry))
        definitions = (
            getattr(self.s.o.harness.swarm_graph, "checks", {})
            if self.router.path
            else {}
        )
        scope = digest(
            "portfolio-v1", self.router.key(category), self.s.checks, definitions
        )
        task = digest(scope, self.s.task)
        rows = []
        path = self.store()
        if path:
            try:
                rows = [
                    r for r in read(path) if r["scope"] == scope and r["id"] != task
                ]
            except (OSError, ValueError, TypeError, RecursionError):
                self.s.record("evolution-memory", status="unavailable")
        genome, status, gap = evolve(rows)
        action = genome[context]
        preferred = ACTIONS[action]
        supported = [r for r in rows if r["context"] == context]
        promoted = (
            status == "accepted"
            and action != DEFAULT[context]
            and (scope, context) not in self.disabled
            and preferred in values
        )
        # Recheck the alternative on every fifth distinct task in expectation.
        setting = self.s.o.harness.config.get("swarm_pair_probe")
        reusable = path and (
            getattr(self.s, "contract", None) or self.s.path.endswith(".lean")
        )
        audit = (
            explore
            and (setting is True or (setting is None and reusable))
            and int(task[:8], 16) % 5 == 0
            and "pair" in values
            and category in {"counterexample", "logic", "proof", "shared"}
            and (scope, context) not in self.disabled
        )
        if promoted and not audit:
            values[preferred] += min(0.30, 0.05 * len(supported))
        elif audit:
            values["pair"] += 0.25
        for role, bonus in self.local.get(category, {}).items():
            if role in values:
                values[role] += bonus
        self.active = (
            category,
            scope,
            context,
            task,
            preferred if promoted and not audit else None,
        )
        self.s.record(
            "evolution-choice",
            context=context,
            panel=len(rows),
            status=status,
            genome=list(genome),
            gap=gap,
            applied=promoted and not audit,
            audit=bool(audit),
        )

    def observe(self, action, results, feedback):
        if not self.active:
            return
        category, scope, context, task, preferred = self.active
        self.active = None
        outcomes = feedback.last["outcomes"]
        if (
            action == preferred
            and outcomes
            and all(x in {"repeat", "regression", "stalled"} for x in outcomes)
        ):
            self.disabled.add((scope, context))
            self.s.record("evolution-rollback", context=context, action=action)
        if (
            action != "pair"
            or len(results) != 2
            or any(x in {"unknown", "unavailable"} for x in outcomes)
        ):
            return
        a, b = [
            2 if x == "passed" else int(x in {"more_checks", "fewer_failures"})
            for x in outcomes
        ]
        ca, cb = credit(0, a, b, max(a, b))
        self.local[category] = {
            "repair": 0.04 * (ca - cb),
            "independent": 0.04 * (cb - ca),
        }
        self.s.record(
            "portfolio-credit", game="best-of-two", gains=[a, b], twice=[ca, cb]
        )
        if max(a, b) == 2:
            self.pending.append(
                (
                    scope,
                    context,
                    task,
                    tuple(r.source if r.passed else None for r in results),
                )
            )

    def confirm(self, source):
        path = self.store()
        if not path:
            return
        from src.coding.harness import _atomic

        for scope, context, task, winners in self.pending:
            # A different passing draft lacks independent confirmation. Abstain.
            if source not in winners or any(
                x is not None and x != source for x in winners
            ):
                continue
            try:
                with memory_update(path):
                    rows = read(path)
                    rows = [r for r in rows if r["id"] != task]
                    rows.append(
                        {
                            "id": task,
                            "scope": scope,
                            "context": context,
                            "a": int(winners[0] == source),
                            "b": int(winners[1] == source),
                        }
                    )
                    _atomic(path, json.dumps(rows[-256:]))
                self.s.record("evolution-memory", status="confirmed")
            except (OSError, ValueError, TypeError, RecursionError):
                self.s.record("evolution-memory", status="unavailable")
            break
        self.pending.clear()
