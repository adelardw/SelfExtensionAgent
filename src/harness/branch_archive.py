"""Revision-local parent selection and variation of feasible recovery graphs."""

from collections import Counter
from dataclasses import dataclass
from math import exp
from statistics import median


@dataclass(frozen=True)
class Branch:
    actor: str
    source: str
    failed: frozenset[str]


class Archive:
    """One niche per failure mask. No text shared across tasks or actor boundaries."""

    def __init__(self):
        self.parents = {}
        self.visits = Counter()
        self.graphs = Counter()
        self.lineages = {}
        self.pending = None

    def front(self, ledger, check, allowed):
        if check in ledger.unstable or check not in ledger.baseline:
            return []
        base = ledger.baseline[check]
        unique = {}
        for source, actor in self.parents.items():
            row = ledger.rows.get(source, {}).get(check)
            if (
                not row
                or not row.failed
                or not allowed(actor)
                or not base.compatible(row)
                or not row.failed < base.failed
            ):
                continue
            unique.setdefault(row.failed, Branch(actor, source, row.failed))
        return [v for k, v in unique.items() if not any(other < k for other in unique)]

    def select(self, front):
        """Deterministic weighted scheduling, with offspring counted by behaviour."""
        if not front:
            return None
        scores = [-len(c.failed) for c in front]
        center = median(scores)
        scale = max(1, median(abs(x - center) for x in scores))

        def weight(c):
            z = max(-20, min(20, (-len(c.failed) - center) / scale))
            return 1 / ((1 + exp(-z)) * (1 + self.visits[c.failed]))

        return max(front, key=weight)

    def bind(self, source, actor):
        if len(self.parents) < 32:
            self.parents.setdefault(source, actor)

    def cross(self, ledger, check, anchor, allowed):
        """Prefer a complementary patch from another niche over another retry."""
        row = ledger.rows.get(anchor, {}).get(check)
        if not row:
            return None
        return self.select(
            [
                v
                for v in self.front(ledger, check, allowed)
                if row.failed - v.failed and v.failed - row.failed
            ]
        )

    def inherit(self, nodes, outcomes):
        """Keep only edges credited by a strict improvement, never private content."""
        if self.pending is None:
            return
        for node, verdict in zip(nodes, outcomes, strict=True):
            if node and verdict in {"more_checks", "fewer_failures"}:
                self.lineages[node.actor] = self.pending
        self.pending = None

    def graph(self, values, parent, anchor, issues, ledger, check):
        """Mutate actual dispatch choices before pricing. Never add a forbidden edge."""
        row = ledger.rows.get(anchor.source, {}).get(check)
        base = ledger.baseline.get(check)
        if (
            not base
            or not row
            or check in ledger.unstable
            or not row.failed
            or not base.compatible(row)
            or not row.failed <= base.failed
        ):
            return None
        peer = issues.get("peer_evidence", {})
        vertical = parent != "main"
        # Add a second, blind branch for independent residuals. Collapse to
        # one focused integrator after a gain or a complementary handoff.
        action = (
            "repair"
            if row.failed < base.failed or peer or vertical
            else ("pair" if len(row.failed) > 1 else "independent")
        )
        # A graph is a sequence of typed waves. A pair has both a
        # repair child and an independent one. Cross only feasible roles.
        left = self.lineages.get(anchor.actor)
        right = self.lineages.get(peer.get("actor"))
        operation = "seed"
        if left and right and left != right and "pair" in values:
            action, operation = "pair", "cross"
        elif left:
            operation = "retain" if left == action else "mutate"
        if action in values:
            key = (vertical, bool(peer), action)
            values[action] += 0.36 / (1 + self.graphs[key])
        return (vertical, bool(peer), row.failed, action, operation)
