"""One search, no learned parameters. Decide whether to return the next slot to the owner."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.coding.swarm_utility import signature


@dataclass
class Marginal:
    # Each observation belongs to one artifact and one verifier revision.
    previous: int = 0
    spend: int = 0
    best: int = 0
    stale: int = 0
    calls: int = 0
    labels: set = field(default_factory=set)
    diagnoses: set = field(default_factory=set)
    dispatched: int = 0
    cap: int | None = None
    last_action: str = ""

    def observe(self, records, failures, spent, slots, tokens):
        """One decision per completed wave, including waves of duplicate drafts.

        The unit of benefit is evidence. A net increase in simultaneously passed
        checks counts more than a new diagnostic. This is a priority heuristic,
        not an estimate of correctness or a probability.
        """
        if self.cap is not None and self.calls == self.dispatched:
            return None
        first = self.cap is None
        count = self.dispatched - self.calls
        passed = [set(good) for good, _ in records.values()]
        coverage = max(map(len, passed), default=0)
        labels = set().union(*passed)
        messages = {signature(message) for _, _, message in failures if message.strip()}
        gain = max(0, coverage - self.best)
        new = len(labels - self.labels)
        distinct = len(messages - self.diagnoses)
        delta = max(0, spent - self.spend)
        if not first:
            self.previous = max(1, (delta + count - 1) // count)
            self.stale = 0 if gain or new else self.stale + 1
        self.spend = spent
        self.calls = self.dispatched
        self.best = max(self.best, coverage)
        self.diagnoses.update(messages)
        self.labels.update(labels)
        # One prior attempt, discounted for each unproductive wave. The owner
        # can work on a joint solution without transmitting the draft again.
        benefit = 1 + 2 * min(2, gain) + min(2, new) + min(1, distinct)
        estimate = max(1000, self.previous or 3000)
        affordable = max(0, min(slots, tokens // estimate))
        # Reserve the owner's existing floor even if the new estimate is low.
        # Release after two stalls with no new evidence, or three with churn.
        if (
            first
            and len(failures) == 1
            and not labels
            and any(
                error in failures[0][2]
                for error in ("SyntaxError:", "IndentationError:", "TabError:")
            )
        ):
            action, cap = "owner", 0
        elif self.dispatched >= 3 and (
            self.stale >= 3 or (self.stale >= 2 and not distinct)
        ):
            action, cap = "return", 0
        elif affordable == 0:
            action, cap = "reserve", 0
        elif self.stale and benefit * affordable <= (1 + self.stale) * max(1, count):
            action, cap = "narrow", 1
        else:
            action, cap = "delegate", affordable
        self.last_action = action
        self.cap = cap
        return {
            "action": action,
            "limit": cap,
            "slots": slots,
            "available_tokens": tokens,
            "measured_tokens": delta if not first else 0,
            "expected_tokens": estimate,
            "gain": gain,
            "new_checks": new,
            "new_diagnostics": distinct,
            "stalls": self.stale,
            "workers": count,
            "evidence_weight": benefit,
        }
