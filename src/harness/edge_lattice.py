"""Edit-local policy for optional diagnostic cards, never for permissions.

Each wave has at most two eligible cards. The admissible masks form the
down-set of (available & ceiling). Estimate whole masks within the same
availability stratum, since a peer card alone need not behave like the same
card alongside a parent. Scores are observational, not causal estimates.
"""

import json
from collections import Counter

from .coevolution import group_value

CARDS = {1: "peer_evidence", 2: "parent_evidence"}
NAMES = ("isolated", "horizontal", "vertical", "both")


def mask(issues):
    return sum(bit for bit, field in CARDS.items() if field in issues)


def peer_value(card, remaining, *, scarce=False, coverage=None):
    """Conservative coverage proxy. No claim of calibrated success probabilities.

    Credit the fraction of unresolved cases covered by this peer, discounted
    by conflicts with the recipient. Charge the serialized marginal bytes.
    """
    size = len(json.dumps({"peer_evidence": card}, ensure_ascii=False).encode()) - 2
    fixes, protect = coverage or (card["peer_fixes"], card["protect"])
    return 0.25 * fixes / (remaining + protect) - size / (1024 if scarce else 2048)


class EdgeLattice:
    """One bounded search. Only scalar statistics survive between waves."""

    def __init__(self, ceiling=3):
        if type(ceiling) is not int or not 0 <= ceiling <= 3:
            raise ValueError("swarm_edge_mask must be an integer in [0, 3]")
        self.ceiling = ceiling
        self.counts = Counter()
        self.rewards = Counter()

    def select(self, hints, *, gain, scarce, defer=False):
        """Remove optional cards in place. Cost measures proposed bytes per recipient."""
        offered = mask(hints)
        allowed = offered & self.ceiling
        peer = hints.get("peer_evidence", {})
        contrast = any(
            peer.get(k) for k in ("peer_passes", "peer_fixes", "progress", "fix")
        )
        estimates = {}
        for choice in range(4):
            if choice & ~allowed:
                continue
            cards = {k: hints[k] for bit, k in CARDS.items() if choice & bit}
            size = len(json.dumps(cards, ensure_ascii=False).encode()) - 2
            # Initial preferences are weak compared with one measured gain
            # or stall. Compare evidence value and byte cost independently.
            prior = (0.25 if contrast else 0.10) if choice & 1 else 0.0
            if choice & 2:
                prior += (
                    0.12 if gain or hints["parent_evidence"].get("remaining") else 0.04
                )
            key = offered, choice
            support = self.counts[key]
            value = (prior + self.rewards[key]) / (1 + support)
            price = size / (1024 if scarce else 2048)
            estimates[choice] = (value - price, size, support, value, price)
        winner = max(estimates, key=lambda x: (estimates[x][0], -estimates[x][1], -x))
        for bit, field in CARDS.items():
            if not (allowed if defer else winner) & bit:
                hints.pop(field, None)
        _, size, support, value, price = estimates[winner]
        return {
            "offered": offered,
            "allowed": allowed,
            "selected": winner,
            "estimated_value": round(value, 6),
            "byte_price": round(price, 6),
            "proposed_bytes": size,
            "support": support,
        }

    def observe(self, decision, verdicts):
        """A missing or non-comparable slot invalidates the entire wave."""
        if not verdicts or (reward := group_value(verdicts)) is None:
            return None
        key = decision["offered"], decision["selected"]
        self.counts[key] += 1
        self.rewards[key] += reward / 4
        return float(reward / 4)
