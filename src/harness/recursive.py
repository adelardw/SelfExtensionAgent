"""Checked recursive search. The host owns permissions, execution and accounting."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace

from src.coding.swarm_components import repair_focus, replacements
from src.coding.swarm_context import excerpt
from src.coding.swarm_evidence import diagnostic_rank
from src.coding.swarm_utility import signature

from .edge_lattice import NAMES, EdgeLattice, mask
from .recovery import fingerprint


@dataclass(frozen=True)
class Job:
    role: str
    context: dict
    effort: str
    instruction: str


@dataclass(frozen=True)
class Candidate:
    actor: str
    source: str
    passed: bool
    error: str = ""
    checks: int = 0


def credit(base, a, b, joint):
    """Twice the two-player Shapley values for a measured coalition table."""
    return (a - base + joint - b, b - base + joint - a)


class Recursive:
    """One edit, one owner, one shared pool. The frontier is an explicit recursion stack.

    A worker can head its own group. All returned drafts are untrusted until
    checked. IDs are local to this invocation. No cross-project memory.
    """

    def __init__(
        self,
        budget,
        *,
        depth,
        width,
        python=False,
        context_bytes=3600,
        exchange="legacy",
        lattice=None,
        evidence_flow=False,
    ):
        if any(
            type(n) is not int or n < 1 for n in (budget, depth, width, context_bytes)
        ):
            raise ValueError("positive limits required")
        if exchange not in {
            "auto",
            "legacy",
            "isolated",
            "horizontal",
            "vertical",
            "both",
        }:
            raise ValueError("unknown exchange policy")
        self.exchange = exchange
        if lattice is not None and exchange != "auto":
            raise ValueError("edge selection requires automatic exchange")
        self.lattice = lattice
        self.flow = bool(evidence_flow and lattice is not None and exchange == "auto")
        self.delivered = set()
        self.packet_focus = False
        self.decision = None
        self.left = budget
        self.depth = depth
        self.width = width
        self.python = python
        self.context_bytes = context_bytes
        self.parents = {"main": None}
        self.level = {"main": 0}
        self.history = []
        self.seen = {}
        self.tried = Counter()
        self.failures = Counter()
        self.events = []
        self.local_left = min(4, budget)
        self.roles = {}
        self.gains = Counter()
        self.feedback = None
        self.shareable = lambda actor: True

    def remember(self, c):
        if not isinstance(c, Candidate) or type(c.passed) is not bool:
            raise TypeError("explicit verdict required")
        ref = fingerprint(c.source)
        if ref in self.seen:
            if self.seen[ref].passed != c.passed:
                raise ValueError("inconsistent verifier")
            self.events.append({"kind": "repeat", "actor": c.actor, "ref": ref})
            return
        self.seen[ref] = c
        self.history.append(c)
        if not c.passed:
            self.failures[signature(c.error)] += 1

    def rank(self, c):
        # Prefer a verified reduction of the failed set over superficial changes
        # in log wording, while retaining the old rank outside adaptive recovery.
        preferred = bool(self.feedback and self.feedback.best == c.source)
        return (
            c.passed,
            (preferred, diagnostic_rank(c.checks, c.error)),
            -self.tried[c.actor],
        )

    def _gain(self, candidate):
        """Extra passed checks or a measured reduction of the failure set."""
        parent = self.parents.get(candidate.actor)
        baseline = next((x for x in self.history if x.actor == parent), None)
        if self.exchange == "auto" and self.feedback and baseline:
            return self.feedback.compare(baseline, candidate) in {
                "passed",
                "more_checks",
                "fewer_failures",
            }
        return bool(
            baseline
            and (
                candidate.checks > baseline.checks
                or (self.feedback and self.feedback.best == candidate.source)
            )
        )

    def _contrast(self, a, b):
        """Stable indices in the registered public check order. No private text."""
        if not self.feedback:
            return {}
        search = self.feedback.search
        rows = getattr(search, "contract_checks", {})
        x, y = rows.get(a.source), rows.get(b.source)
        checks = getattr(search, "checks", ())
        if (
            not x
            or not y
            or not checks
            or any(c.source in self.feedback.incomplete for c in (a, b))
        ):
            return {}
        if any(ok & bad or ok | bad != set(checks) for ok, bad in (x, y)):
            return {}
        if self.feedback.ledger and self.feedback.ledger.unstable.intersection(checks):
            return {}
        gained = [i for i, k in enumerate(checks) if k in y[0] - x[0]]
        keep = [i for i, k in enumerate(checks) if k in x[0] - y[0]]
        if not gained:
            if len(checks) == 1 and getattr(self.feedback, "archive", None):
                ledger = self.feedback.ledger
                label = checks[0]
                left, right = (ledger.rows.get(c.source, {}).get(label) for c in (a, b))
                if (
                    left
                    and right
                    and left.compatible(right)
                    and left.failed - right.failed
                ):
                    return {
                        "peer_fixes": len(left.failed - right.failed),
                        "protect": len(right.failed - left.failed),
                    }
            return {}
        return {"peer_passes": gained[:8], "preserve": keep[:8]}

    def _informative(self, a, b):
        from .failure_feedback import symptom

        return bool(
            self._contrast(a, b)
            or (a.error and b.error and symptom(a.error) != symptom(b.error))
        )

    def _addressed(self):
        joint = getattr(getattr(self.feedback, "search", None), "joint", None)
        return (
            self.exchange == "auto"
            and self.lattice is not None
            and getattr(getattr(joint, "collective", None), "addressed", False)
            and len(self.feedback.search.checks) == 1
            and self.feedback.search.checks[0] in self.feedback.seeded
        )

    def _market(self, anchor):
        """Only counts and explicitly public witnesses can leave the host."""
        from .collective_policy import residual
        from .edge_lattice import peer_value
        from .peer_examples import public_delta

        offers = []
        if not self.lattice.ceiling & 1 or not self.shareable(anchor.actor):
            return offers
        needed = residual(self.feedback, anchor)
        if not needed:
            return offers
        base = self.feedback.ledger.baseline[self.feedback.search.checks[0]].failed
        if not needed <= base:
            return offers
        for donor in self.history:
            if (
                donor.actor not in self.roles
                or donor.actor == anchor.actor
                or not self.shareable(donor.actor)
            ):
                continue
            other = residual(self.feedback, donor)
            if not other or not other < base or not needed - other:
                continue
            # Do not relabel an ancestor's work as peer evidence.
            if anchor.actor != "main" and (
                self._ancestor(anchor.actor, donor.actor)
                or self._ancestor(donor.actor, anchor.actor)
            ):
                continue
            card = {
                "actor": donor.actor,
                "peer_fixes": len(needed - other),
                "protect": len(other - needed),
            }
            search = self.feedback.search
            card.update(
                public_delta(search, search.checks[0], needed - other, other - needed)
            )
            # A final merge often has room for a discriminating example but
            # not its verbose metadata. Compact before dropping the example.
            value = peer_value(card, len(needed), scarce=self.left == 1)
            if value <= 0 and "fix" in card:
                card.pop("protect")
                card.pop("peer_fixes")
                value = peer_value(
                    card,
                    len(needed),
                    scarce=self.left == 1,
                    coverage=(len(needed - other), len(other - needed)),
                )
            if value <= 0 and ("fix" in card or "keep" in card):
                card.pop("fix", None)
                card.pop("keep", None)
                card.update(peer_fixes=len(needed - other), protect=len(other - needed))
                value = peer_value(card, len(needed), scarce=self.left == 1)
            if value > 0:
                offers.append((value, card))
        return offers

    def _ancestor(self, node, child):
        while (child := self.parents.get(child)) is not None:
            if child == node:
                return True
        return False

    def _parent(self, candidates):
        fallback = max(candidates, key=lambda x: (self._gain(x), self.rank(x)))
        archive = getattr(self.feedback, "archive", None)
        if not archive or len(self.feedback.search.checks) != 1:
            return fallback
        actors = {c.actor: c for c in candidates}
        check = self.feedback.search.checks[0]
        front = archive.front(
            self.feedback.ledger,
            check,
            lambda a: a in actors and self.shareable(a) and self.feedback.allowed(a),
        )
        if self._addressed() and front:
            # Compare expected reach of admissible pairs. Keep the existing
            # scheduler as tie-breaker, including when all donors abstain.
            prices = {
                b.actor: max(
                    (v for v, card in self._market(actors[b.actor]) if "fix" in card),
                    default=0,
                )
                for b in front
            }
            best = max(prices.values())
            front = [b for b in front if prices[b.actor] == best]
        choice = archive.select(front)
        if choice:
            self.events.append(
                {"kind": "select-parent", "actor": choice.actor, "choices": len(front)}
            )
            return actors[choice.actor]
        return fallback

    def _partial_branch(self, node):
        """Schedule one residual experiment. Never award credit for changed errors."""
        if not self.flow or not self.feedback or self.left != 1 or not node.source:
            return False
        from .evidence_flow import public_mask

        parent = self.history[0]
        if self.parents.get(node.actor) != "main" or not parent:
            return False
        before = public_mask(self, parent)
        after = public_mask(self, node)
        if not after or not before or not after < before:
            return False
        if any(s in node.error for s in ("ProcessFailure", "InvalidReport")):
            return False
        return self.feedback.compare(parent, node) == "unknown"

    def _deepen(self, node):
        if self.flow and self.feedback and not self._addressed():
            from .evidence_flow import offer

            if offer(self, node, node.actor):
                return True
        if self._gain(node):
            return True
        # A pair of complementary observations can justify one synthesis
        # even when neither draft individually passes another check.
        return any(
            x.actor in self.roles
            and x.actor != node.actor
            and self.parents[x.actor] == self.parents[node.actor]
            and self.shareable(x.actor)
            and self._informative(node, x)
            for x in self.history
        )

    def plan(self, parent, anchor, capacity):
        available = min(self.left, capacity, self.width)
        if not available:
            return []
        merge = self.left == 1
        repeat = self.failures[signature(anchor.error)] > 1
        opposing = next(
            (
                x
                for x in sorted(
                    self.history,
                    key=lambda x: (
                        self.parents[x.actor] == self.parents[anchor.actor],
                        self.rank(x),
                    ),
                    reverse=True,
                )
                if x.actor != anchor.actor
                and x.source
                and x.error
                and signature(x.error) != signature(anchor.error)
            ),
            None,
        )
        packet = {
            "draft": excerpt(anchor.source, self.context_bytes),
            "failure": excerpt(anchor.error, min(self.context_bytes, 650)),
        }
        # Transfer at most one peer diagnosis. Never send another private history.
        hints = {}
        if self.exchange == "legacy" and opposing:
            hints["other_failure"] = excerpt(opposing.error, 320)
        elif self._addressed():
            offers = self._market(anchor)
            value, card = max(offers, key=lambda item: item[0], default=(0, None))
            if card:
                hints["peer_evidence"] = card
            self.events.append(
                {
                    "kind": "peer-market",
                    "anchor": anchor.actor,
                    "offers": len(offers),
                    "source": card["actor"] if card else None,
                    "net": round(value, 6),
                }
            )
        elif self.flow and self.feedback and len(self.feedback.search.checks) > 1:
            from .evidence_flow import offer

            bid = offer(self, anchor, parent)
            if bid:
                hints["peer_evidence"] = bid.card
                self.events.append(
                    {
                        "kind": "offer",
                        "source": bid.donor.actor,
                        "parent": parent,
                        "fixes": len(bid.card["peer_passes"]),
                        "protect": len(bid.card["preserve"]),
                        "value": round(bid.value, 5),
                    }
                )
        elif self.exchange in {"auto", "horizontal", "both"}:
            # Only a checked sibling diagnostic. No raw draft, user messages
            # or local state cross this edge, even if a branch has been steered.
            from .failure_feedback import symptom

            cohort = self.parents[anchor.actor] if anchor.actor != "main" else parent
            peers = [
                x
                for x in self.history
                if x.actor in self.roles
                and x.actor != anchor.actor
                and x.error
                and self.shareable(x.actor)
                and self.parents[x.actor] == cohort
                and (self.exchange != "auto" or self._informative(anchor, x))
            ]
            if peers:
                donor = max(
                    peers,
                    key=lambda x: (
                        bool(self._contrast(anchor, x)),
                        signature(x.error) != signature(anchor.error),
                        self.rank(x),
                    ),
                )
                hints["peer_evidence"] = {
                    "actor": donor.actor,
                    **self._contrast(anchor, donor),
                    "role": self.roles[donor.actor],
                    "checks_passed": donor.checks,
                    "symptom": symptom(donor.error),
                    "same_failure": signature(donor.error) == signature(anchor.error),
                }
            elif self.exchange == "auto" and self.feedback:
                # A different group gets only evidence of strict progress,
                # never a diagnostic containing data or targeted instructions.
                for donor in reversed(self.history):
                    if (
                        donor.actor in self.roles
                        and self.parents[donor.actor] != cohort
                        and self.shareable(donor.actor)
                        and self.feedback.compare(anchor, donor)
                        in {"more_checks", "fewer_failures"}
                    ):
                        hints["peer_evidence"] = {
                            "actor": donor.actor,
                            "role": self.roles[donor.actor],
                            "checks_passed": donor.checks,
                            "progress": self.feedback.compare(anchor, donor),
                        }
                        break
        if self.exchange != "legacy":
            # Don't leak an excluded diagnostic via a review draft.
            opposing = None
        if self.exchange in {"auto", "vertical", "both"} and anchor.actor in self.roles:
            hints["parent_evidence"] = {
                "actor": anchor.actor,
                "role": self.roles[anchor.actor],
                "checks_passed": anchor.checks,
            }
        if self.exchange == "auto":
            joint = getattr(getattr(self.feedback, "search", None), "joint", None)
            if (
                getattr(joint, "collective", None)
                and self.lattice
                and self.feedback.allowed(anchor.actor)
            ):
                from .collective_policy import residual

                if failed := residual(self.feedback, anchor):
                    # The root can transmit an aggregate even before any peer
                    # has succeeded. No test names, outputs or private history.
                    base = self.feedback.ledger.baseline[self.feedback.search.checks[0]]
                    hints["parent_evidence"] = {
                        "actor": anchor.actor,
                        "remaining": len(failed),
                        "fixed": len(base.failed - failed),
                        "regressions": len(failed - base.failed),
                    }
            if self.lattice is not None:
                self.decision = self.lattice.select(
                    hints,
                    gain=self._gain(anchor),
                    scarce=self.left == 1,
                    defer=bool(getattr(joint, "collective", None)),
                )
                self.events.append(
                    {"kind": "lattice", "parent": parent, **self.decision}
                )
            topology = NAMES[mask(hints)]
            self.events.append(
                {
                    "kind": "topology",
                    "selected": topology,
                    "parent": parent,
                    "measured_gain": self._gain(anchor),
                    "remaining": self.left,
                    "capacity": available,
                }
            )
        if repeat:
            hints["avoid"] = (
                "Same failure observed in several drafts. Change method rather than repeating the edit."
            )
        if self.python:
            focus = repair_focus(anchor.source, anchor.error)
            if focus:
                hints["focus"] = focus
        if hints:
            packet["possible_issues"] = hints
        fix = Job(
            "repair",
            packet,
            "medium" if merge else "low",
            "Resolve both diagnostics if applicable. Integrate and return one complete correction."
            if merge
            else "Correct the failed draft. Retain the interfaces. Check edge cases and return the full correction.",
        )
        if self.flow and self.feedback and not self._addressed():
            from .evidence_flow import public_mask

            failed = public_mask(self, anchor)
            peer = hints.get("peer_evidence", {})
            focus = peer.get("peer_passes") or sorted(failed or ())[:8]
            if focus and self.packet_focus:
                # The host may strip optional context after binding a private recipe.
                packet["possible_issues"] = {**hints, "failed_public_indices": focus}
            elif focus:
                fix = replace(
                    fix,
                    instruction=fix.instruction
                    + f" Focus on failed checks {focus} (zero-based public order). Preserve all passing checks.",
                )
            if peer or (failed and len(failed) == 1 and not repeat) or self.left <= 2:
                # One focused integration instead of two correlated edits. The
                # outer recovery policy still owns the spending decision.
                self.events.append(
                    {
                        "kind": "narrow",
                        "parent": parent,
                        "reason": "integrate" if peer else "limited",
                    }
                )
                return [fix]
        if merge:
            return [fix]
        # A re-derivation stays blind to the implementation. Preserve the
        # selected evidence edges even if pricing chooses it over a repair.
        evidence = {
            k: v for k, v in hints.items() if k in {"peer_evidence", "parent_evidence"}
        }
        independent = Job(
            "reason",
            {"possible_issues": evidence} if evidence else {},
            "medium",
            "Independently derive a different solution. Check invariants, boundary conditions and types.",
        )
        if self.flow and self.feedback and not self._addressed():
            # A second method is blind to both the draft and the peer diagnosis.
            # Do not train the edge estimator on a partially exposed pair.
            independent = Job(
                "reason",
                {},
                "medium",
                "Derive a complete answer from the contract alone. Start with the hardest "
                "boundary condition and check the invalid input behavior before normal examples.",
            )
        # Reserve one final root call. Repeated failures favor exploration.
        jobs = (
            [independent, fix]
            if repeat or self.gains["reason"] > self.gains["repair"]
            else [fix, independent]
        )
        # For a localized formatting defect, buy one correction before branching.
        if (
            not repeat
            and not self.tried[parent]
            and any(k in anchor.error for k in ("SyntaxError", "IndentationError"))
        ):
            return [fix]
        if self.tried[parent] and not opposing and self.exchange == "legacy":
            jobs[0] = Job(
                "implement",
                {},
                "low",
                "Restart from the contract using the simplest compatible method.",
            )
        # Spend extra parallel slots only after distinct failed branches stall.
        if repeat and opposing and available > 2:
            jobs.append(
                Job(
                    "review",
                    {"draft": excerpt(opposing.source, self.context_bytes)},
                    "low",
                    "Find the smallest counterexample to this draft and submit a full revision.",
                )
            )
        if self.exchange == "legacy" and repeat and available > len(jobs):
            for donor in sorted(self.history, key=self.rank, reverse=True):
                if len(jobs) >= min(available, self.left - 1):
                    break
                if (
                    donor.actor
                    not in {anchor.actor, opposing.actor if opposing else None}
                    and donor.source
                ):
                    jobs.append(
                        Job(
                            "review",
                            {"draft": excerpt(donor.source, self.context_bytes)},
                            "low",
                            "Independently review this alternative, correct defects and return the complete result.",
                        )
                    )
        return jobs[: min(available, self.left - 1)]

    async def solve(
        self,
        initial,
        dispatch,
        *,
        capacity: Callable,
        current=lambda: True,
        compose=None,
        choose=None,
        finite=None,
    ):
        """dispatch(parent, jobs) -> checked Candidate list in job order.

        Missing proposals must occupy their own slot as None. A missing verdict
        cannot certify success. The host revalidates the final live revision.
        """
        if self.history or initial.actor != "main":
            raise ValueError("one fresh root required")
        self.remember(initial)
        frontier = [initial]
        if finite is not None and current() and not initial.passed:
            from .finite_repair import FiniteRepair

            if not isinstance(finite, FiniteRepair):
                raise TypeError("explicit finite-domain adapter required")
            old = finite.attempts
            repaired = finite.search([initial.source], current=current)
            self.events.append(
                {
                    "kind": "finite-repair",
                    "checks": finite.attempts - old,
                    "accepted": repaired is not None,
                }
            )
            if not current():
                return None
            if repaired is not None:
                # The adapter owns this result. Never credit a language-model worker.
                return Candidate("local-repair", repaired, True)
        while self.left and current():
            passed = next((c for c in self.history if c.passed), None)
            if passed:
                return passed
            anchor = max(self.history, key=self.rank)
            parent = "main"
            if self.exchange in {"horizontal", "isolated"}:
                anchor = initial
            routed = None
            while (
                (self.left > 1 or (self.exchange == "auto" and self.feedback))
                and frontier
                and self.exchange not in {"horizontal", "isolated"}
            ):
                if self.exchange == "auto":
                    candidates = [
                        x
                        for x in frontier
                        if x.actor in self.roles
                        and self.shareable(x.actor)
                        and (
                            (self._deepen(x) if self.left > 1 else self._gain(x))
                            or self._partial_branch(x)
                        )
                    ]
                    if not candidates:
                        break
                    if self.flow and self.feedback and not self._addressed():
                        from .evidence_flow import select_parent

                        routed = select_parent(
                            self,
                            [x for x in candidates if self.level[x.actor] < self.depth],
                        )
                    node = routed.anchor if routed else self._parent(candidates)
                else:
                    node = max(frontier, key=self.rank)
                    if node.actor != "main" and not self.shareable(node.actor):
                        frontier.remove(node)
                        continue
                if (
                    self.feedback
                    and self.feedback.best == anchor.source
                    and node != anchor
                    and not routed
                    and not (
                        getattr(self.feedback, "archive", None) and self._gain(node)
                    )
                ):
                    # Return a partial gain to the owner rather than spending it on an older failure.
                    break
                frontier.remove(node)
                if self.level[node.actor] < self.depth and capacity(node.actor) > 0:
                    parent = node.actor
                    if routed:
                        self.events.append(
                            {
                                "kind": "route",
                                "actor": node.actor,
                                "donor": routed.donor.actor,
                            }
                        )
                    anchor = node
                    break
            if parent == "main" and anchor.actor != "main":
                self.events.append({"kind": "return", "origin": anchor.actor})
                transfer = (
                    self.exchange == "auto"
                    and self.feedback
                    and self.feedback.best == anchor.source
                    and self.shareable(anchor.actor)
                    and self.feedback.compare(initial, anchor)
                    in {"more_checks", "fewer_failures"}
                )
                if transfer:
                    self.events.append(
                        {"kind": "partial-return", "origin": anchor.actor}
                    )
                elif self.exchange != "legacy":
                    anchor = initial
            jobs = self.plan(parent, anchor, capacity(parent))
            if jobs and parent != "main" and self._partial_branch(anchor):
                self.events.append({"kind": "residual-branch", "actor": parent})
                jobs = [
                    replace(j, instruction=j.instruction + " The draft passed more public checks, "
                            "but a remaining failure changed. Trace the failing input through this "
                            "draft. Preserve passing behavior and fix only the residual defect.")
                    for j in jobs
                ]
            if jobs and choose:
                jobs = choose(parent, anchor, jobs)
            if not jobs:
                break
            if self.decision is not None:
                actual = {mask(j.context.get("possible_issues", {})) for j in jobs}
                if actual != {self.decision["selected"]}:
                    # Post-pricing mutation or randomized withholding changes
                    # the intervention. Do not credit the original mask.
                    self.events.append(
                        {"kind": "lattice-override", "assigned": sorted(actual)}
                    )
                    self.decision = None
            self.left -= len(jobs)
            self.tried[parent] += 1
            for job in jobs:
                peer = job.context.get("possible_issues", {}).get("peer_evidence")
                if peer:
                    self.events.append(
                        {
                            "kind": "handoff",
                            "source": peer["actor"],
                            "parent": parent,
                            "role": job.role,
                        }
                    )
            self.events.append(
                {
                    "kind": "group",
                    "parent": parent,
                    "level": self.level[parent] + 1,
                    "roles": [j.role for j in jobs],
                    "left": self.left,
                    "source": anchor.actor,
                    "peer_actor": next(
                        (
                            x.actor
                            for x in self.history
                            if any(
                                j.context.get("possible_issues", {}).get(
                                    "other_failure"
                                )
                                == excerpt(x.error, 320)
                                for j in jobs
                            )
                        ),
                        None,
                    ),
                    "peer": any(
                        {"other_failure", "peer_evidence"}.intersection(
                            j.context.get("possible_issues", {})
                        )
                        for j in jobs
                    ),
                }
            )
            trace = getattr(getattr(self.feedback, "search", None), "trace", ())
            start = len(trace)
            replies = await dispatch(parent, jobs)
            if not current() or replies is None:
                return None
            if len(replies) != len(jobs):
                raise ValueError("missing worker slots")
            for job, c in zip(jobs, replies, strict=True):
                if c is None:
                    continue
                if c.actor in self.parents:
                    raise ValueError("repeated actor")
                self.level[c.actor] = self.level[parent] + 1
                self.parents[c.actor] = parent
                self.roles[c.actor] = job.role
                if fingerprint(c.source) not in self.seen:
                    if self.rank(c)[:2] > self.rank(anchor)[:2]:
                        self.gains[job.role] += 1
                    if not c.passed:
                        frontier.append(c)
                self.remember(c)
            if not current():
                return None
            if self.flow and self.feedback and self.lattice.ceiling & 1:
                from .evidence_flow import public_mask

                # Deduplicate only actual handoffs, including when a later
                # policy changed the proposal. Missing or filtered data is free to retry.
                recipients = {c.actor for c in replies if c and self.shareable(c.actor)}
                for e in trace[start:]:
                    if (
                        e.get("kind") == "exchange-input"
                        and e.get("edge") == "peer_evidence"
                        and e.get("actor") in recipients
                    ):
                        donor = next(
                            (x for x in self.history if x.actor == e.get("source")),
                            None,
                        )
                        if donor and (other := public_mask(self, donor)):
                            self.delivered.add(
                                (parent, public_mask(self, anchor), other)
                            )
            if self.decision is not None:
                self._observe_edges(anchor, replies, trace[start:])
            if any(c.passed for c in self.history):
                break
            if self.python and compose and self.local_left:
                eligible = [x for x in self.history if self.shareable(x.actor)]
                ranked = sorted(eligible, key=self.rank, reverse=True)[:5]
                if len(ranked) < 2:
                    continue
                best = ranked[0]
                swaps = replacements(
                    (best.actor, best.source),
                    [(x.actor, x.source) for x in ranked[1:]],
                    best.error,
                )
                for _, peer, unit, source in swaps or ():
                    if fingerprint(source) in self.seen:
                        continue
                    if not current():
                        return None
                    self.local_left -= 1
                    merged = await compose(source)
                    if merged is None or not current():
                        return None
                    if merged.source != source or merged.actor in self.parents:
                        raise ValueError("unexpected composition")
                    self.parents[merged.actor] = best.actor
                    self.level[merged.actor] = self.level[best.actor]
                    self.remember(merged)
                    donor = next(x for x in ranked if x.actor == peer)
                    if self.exchange == "auto" and self.feedback:
                        outcome = self.feedback.compare(best, merged)
                        self.events.append(
                            {"kind": "splice-verdict", "outcome": outcome}
                        )
                        gains = {"passed", "more_checks", "fewer_failures"}
                        if (
                            outcome not in gains
                            or self.feedback.compare(initial, merged) not in gains
                        ):
                            if self.local_left:
                                continue
                            break
                        self.feedback.best, self.feedback.best_result = source, merged

                    def value(x):
                        return 1 + x.checks if x.passed else x.checks

                    # Marginal value above an empty baseline for this exact splice.
                    pair = credit(0, value(best), value(donor), value(merged))
                    for participant, amount in zip([best, donor], pair, strict=True):
                        if participant.actor in self.roles:
                            self.gains[self.roles[participant.actor]] += amount
                    self.events.append(
                        {
                            "kind": "compose",
                            "base": best.actor,
                            "donor": peer,
                            "twice_credit": list(pair),
                            "size": len(unit),
                            "passed": merged.passed,
                        }
                    )
                    break
        return next((c for c in self.history if c.passed), None) if current() else None

    def _observe_edges(self, anchor, replies, trace):
        """Only credit checked, complete waves with matching input packets."""
        selected = self.decision["selected"]
        packets = {e["actor"]: {} for e in trace if e["kind"] == "delivery"}
        for e in trace:
            if e["kind"] == "exchange-input" and e["actor"] in packets:
                packets[e["actor"]][e["edge"]] = e["source"]
        observed = all(
            c is not None
            and c.actor in packets
            and self.shareable(c.actor)
            and mask(packets[c.actor]) == selected
            and all(self.shareable(a) for a in packets[c.actor].values())
            for c in replies
        )
        reward = None
        if observed and self.feedback:
            verdicts = [self.feedback.compare(anchor, c) for c in replies]
            reward = self.lattice.observe(self.decision, verdicts)
        self.events.append(
            {
                "kind": "lattice-result",
                "selected": selected,
                "matched": observed,
                "reward": reward,
            }
        )


async def checked_search(search, source):
    """Adapt live scheduler waves to the same coordinator used for evaluation."""
    from src.coding.swarm_evidence import indent_proof

    if search.passing:
        return search.passing[0]
    config = search.o.config
    capacity = search.capacity()
    if not capacity or not search.failed:
        return None
    cfg = search.o.harness.config
    controller = Recursive(
        capacity,
        depth=int(config.get("max_depth", 3)),
        width=int(config.get("max_branches", 3)),
        python=search.path.endswith(".py") and not search.expected,
        exchange=cfg.get("swarm_exchange", "legacy"),
        evidence_flow=cfg.get("swarm_evidence_flow") is True,
        lattice=EdgeLattice(cfg.get("swarm_edge_mask", 3))
        if cfg.get(
            "swarm_edge_lattice",
            cfg.get("swarm_evidence_flow") is True
            and cfg.get("swarm_exchange") == "auto",
        )
        is True
        else None,
    )

    controller.packet_focus = True
    controller.feedback = getattr(search, "evidence", None)
    control = getattr(search.o, "control", None)
    if control and hasattr(control, "version"):

        def shareable(actor):
            scheduler = getattr(search.o, "scheduler", None)
            catalogue = getattr(scheduler, "harnesses", None)
            if catalogue and catalogue.enabled:
                node = scheduler.nodes.get(actor)
                if (
                    not node
                    or not node.binding
                    or any(
                        catalogue.recipes[key].context == "isolated"
                        for key in (node.binding.group, node.binding.agent)
                    )
                ):
                    return False
            return control.version(
                actor
            ) == control.version() and not control.is_cancelled(actor)

        controller.shareable = shareable

    if controller.feedback and getattr(controller.feedback, "archive", None):
        controller.feedback.allowed = lambda actor: (
            actor in ("main", "owner")
            or (actor is not None and controller.shareable(actor))
        )

    def verdict(actor, text):
        if text in search.passing:
            return Candidate(actor, text, True, checks=len(search.checks))
        for original, draft, error in reversed(search.failed):
            if draft == text:
                return Candidate(
                    actor, text, False, error, search.progress[original][0]
                )
        return None

    async def evaluate(actor, text):
        if search.proof_block:
            text = indent_proof(text)
        evidence = controller.feedback
        if evidence and evidence.region:
            text = evidence.normalize(actor, text)
            if text is None:
                return None
        await search.evaluate(actor, text)
        return verdict(actor, text)

    router = getattr(search, "router", None)

    isolated = None

    async def dispatch(parent, jobs):
        nonlocal isolated
        from .peer_sequence import eligible, sequential

        async def batch(group):
            rows = await search.wave(
                [(j.role, j.instruction, j.context) for j in group],
                parent,
                profiles=[j.effort for j in group],
            )
            if rows is None or len(rows) != len(group) or not search.current():
                return None
            return [
                await evaluate(row["id"], row["result"].content) if row else None
                for row in rows
            ]

        async def single(job):
            rows = await batch([job])
            return rows[0] if rows else None

        if eligible(controller, search, jobs):
            results = await sequential(controller, search, jobs, single)
        else:
            results = await batch(jobs)
        if results is None or not search.current():
            if getattr(router, "recovery", None):
                router.recovery.finish([])
            return None
        if router:
            router.wave_result(results)
        # Keep credit for the local counterfactual separate from the failed worker.
        if controller.feedback and not search.passing:
            for row in results:
                if row:
                    isolated = await controller.feedback.isolate(row.actor, row.source)
                    if isolated:
                        break
        return results

    async def compose(text):
        return await evaluate("splice-" + str(len(search.seen)), text)

    initial = verdict("main", source)
    if initial is None:
        return None

    def available(parent):
        slots = search.capacity(parent)
        if slots and getattr(search, "stage_preview", False):
            from .chain import reserve

            if reserve(search, source):
                search.record("chain-reserved", check=search.checks[0])
                return 0
        return slots

    candidate = await controller.solve(
        initial,
        dispatch,
        capacity=available,
        current=lambda: search.current() and isolated is None,
        compose=compose,
        choose=router.choose if router else None,
    )
    for event in controller.events:
        search.record(
            "recursive-" + event["kind"],
            **{k: v for k, v in event.items() if k != "kind"},
        )
    if not search.current():
        return None
    return isolated or (candidate.source if candidate else None)
