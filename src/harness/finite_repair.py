"""Finite-domain repair for explicit, cheap host oracles. No model-supplied code."""

from __future__ import annotations

import json
from collections.abc import Callable
from itertools import combinations
from random import Random


class FiniteRepair:
    """One bounded search across drafts. Conflicts rank trials, never certify them.

    The host owns the domains, conflicts, independent acceptance and cancellation.
    Both callbacks must be pure, total, cheap and time-bounded by the adapter.
    """

    def __init__(
        self,
        domains: tuple[range, ...],
        conflicts: Callable[[tuple[int, ...]], int],
        validate: Callable[[tuple[int, ...]], bool],
        *,
        limit: int,
        seed: int = 0,
    ):
        if (
            type(limit) is not int
            or not 1 <= limit <= 4096
            or type(domains) is not tuple
            or not 1 <= len(domains) <= 64
            or any(
                type(d) is not range
                or not 0 < len(d) <= 64
                or max(abs(d.start), abs(d.stop), abs(d.step)) > 10**6
                for d in domains
            )
            or conflicts is validate
        ):
            raise ValueError("bounded finite domains and independent verifier required")
        self.domains = domains
        self.conflicts = conflicts
        self.validate = validate
        self.limit = limit
        self.rng = Random(seed)
        self.attempts = self.validations = 0
        self.seen = set()

    def _normalize(self, source):
        if type(source) is not str or len(source) > 1024:
            return None
        try:
            values = json.loads(source)
        except (ValueError, RecursionError):
            return None
        if (
            type(values) is not list
            or len(values) != len(self.domains)
            or any(type(x) is not int for x in values)
        ):
            return None
        # Invalid coordinates have no evidential value. Keep the others as a search seed.
        return tuple(
            v if v in d else self.rng.choice(d)
            for v, d in zip(values, self.domains, strict=True)
        )

    def _moves(self, x):
        for i, j in combinations(range(len(x)), 2):
            if x[i] != x[j] and x[i] in self.domains[j] and x[j] in self.domains[i]:
                y = list(x)
                y[i], y[j] = y[j], y[i]
                yield tuple(y)
        for i, d in enumerate(self.domains):
            for v in d:
                if x[i] != v:
                    yield x[:i] + (v,) + x[i + 1 :]

    def search(self, sources, *, current, quota=None):
        """Return a serialized, independently rechecked solution or abstain."""
        if quota is not None and (type(quota) is not int or quota < 0):
            raise ValueError("invalid quota")
        stop = self.limit if quota is None else min(self.limit, self.attempts + quota)
        if self.attempts >= stop or not current():
            return None
        queue = []
        for source in sources[:16]:
            x = self._normalize(source)
            if x is not None and x not in queue:
                queue.append(x)
        if not queue:
            queue = [tuple(self.rng.choice(d) for d in self.domains)]
        while queue and self.attempts < stop and current():
            ranked = []
            for x in queue:
                if self.attempts >= stop or not current():
                    break
                if x in self.seen:
                    continue
                self.seen.add(x)
                self.attempts += 1
                score = self.conflicts(x)
                if type(score) is not int or score < 0:
                    raise ValueError("invalid conflict count")
                if not score and current():
                    self.validations += 1
                    if self.validate(x) is True and current():
                        return json.dumps(x)
                ranked.append((score, self.rng.random(), x))
            if not ranked or self.attempts >= stop or not current():
                break
            # Interleave two basins. No assumption of independence or smoothness.
            lanes = []
            for _, _, x in sorted(ranked)[:2]:
                moves = [v for v in self._moves(x) if v not in self.seen]
                self.rng.shuffle(moves)
                lanes.append(moves)
            queue = []
            while any(lanes):
                for lane in lanes:
                    if lane:
                        queue.append(lane.pop())
        return None
