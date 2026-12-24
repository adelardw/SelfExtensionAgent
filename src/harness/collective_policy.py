"""One revision's market for checked repair work. No model calls or new authority."""

from __future__ import annotations

import json
import math
import secrets
from collections import Counter
from dataclasses import dataclass, replace

from .edge_lattice import CARDS, mask


@dataclass(frozen=True)
class Graph:
    action: str
    edges: int


def variants(seed, elites, actions, ceiling):
    """Close each parent over allowed action substitutions and both bit flips."""
    pool = set()
    for p in (seed, *elites):
        for a in actions:
            base = p.edges & ceiling
            for toggles in range(4):
                if not toggles & ~ceiling:
                    pool.add(Graph(a, base ^ toggles))
    return pool


def restrict(job, selected):
    packet = dict(job.context)
    issues = dict(packet.get("possible_issues", {}))
    for bit, field in CARDS.items():
        if not selected & bit:
            issues.pop(field, None)
    if issues:
        packet["possible_issues"] = issues
    else:
        packet.pop("possible_issues", None)
    return replace(job, context=packet)


def evidence(ledger, check, source):
    if not ledger or check in ledger.unstable:
        return None
    base = ledger.baseline.get(check)
    sample = ledger.rows.get(source, {}).get(check)
    if base and sample and base.compatible(sample):
        return sample.failed
    return None


def residual(feedback, anchor):
    if (
        not feedback
        or len(feedback.search.checks) != 1
        or not feedback.allowed(anchor.actor)
    ):
        return None
    name = feedback.search.checks[0]
    if name not in feedback.seeded or anchor.source in feedback.incomplete:
        return None
    return evidence(feedback.ledger, name, anchor.source)


class Intervention:
    """Sequential randomized encouragement. Never drop mandatory evidence.

    Each assignment has a binary endpoint, including non-delivery. A fixed
    experimental arm has no within-arm causal estimate.
    """

    def __init__(self, mode, record):
        if mode not in ("adaptive", "audit", "send", "hold"):
            raise ValueError("invalid collective mode")
        self.mode, self.record = mode, record
        self.effects = Counter()
        self.counts = Counter()
        self.pending = {}
        self.serial = 0

    def assign(self, channel):
        n = self.counts[channel]
        effect = self.effects[channel] / max(1, n)
        p = {
            "send": 1,
            "hold": 0,
            "audit": 0.5,
            "adaptive": 0.75 if n < 4 else (0.25 if effect < 0 else 0.875),
        }[self.mode]
        send = secrets.randbelow(8) < 8 * p if 0 < p < 1 else bool(p)
        self.serial += 1
        self.pending[self.serial] = (channel, send, p)
        self.record(
            "context-assignment",
            trial=self.serial,
            channel=channel,
            send=send,
            probability=p,
        )
        return self.serial, send

    def close(self, trial, delivered, passed):
        channel, send, p = self.pending.pop(trial)
        weight = None
        if 0 < p < 1:
            weight = int(passed) * (1 / p if send else -1 / (1 - p))
            self.effects[channel] += weight
            self.counts[channel] += 1
        self.record(
            "context-endpoint",
            trial=trial,
            channel=channel,
            delivered=bool(delivered),
            passed=bool(passed),
            itt=weight,
        )


class CollectivePolicy:
    """Proposal scores are local. Only the existing confirmation gate persists wins."""

    def __init__(self, search, mode):
        self.s = search
        cfg = getattr(
            getattr(getattr(search, "o", None), "harness", None), "config", {}
        )
        self.addressed = cfg.get("swarm_addressed", True) is True
        self.received = Counter()
        self.progress = Counter()
        previous = getattr(getattr(search, "joint", None), "collective", None)
        self.context = (
            previous.context if previous else Intervention(mode, search.record)
        )
        from .conjectures import Conjectures

        self.control = cfg.get("swarm_control", True) is True
        # Keep aggregate pair performance only within the operator generation.
        self.generation = getattr(getattr(search, "o", None), "control", None)
        self.generation = self.generation.version() if self.generation else None
        self.conjectures = (previous.conjectures if previous and previous.generation == self.generation
                            else Conjectures())
        self.conjectures.pending = None
        self.counts = Counter()
        self.rewards = Counter()
        self.visits = Counter()
        self.utility = Counter()
        self.elites = {}
        self.pending = None
        self.owner_trial = None
        self.acknowledged = False

    def close(self):
        self.owner_done("unknown")
        for trial in list(self.context.pending):
            self.context.close(trial, False, False)
        self.pending = None

    def owner(self, packet):
        self.owner_done("unknown")
        hints = packet.get("untrusted_context")
        if not isinstance(hints, dict) or not hints.get("untrusted_public_examples"):
            return
        trial, send = self.context.assign("public-examples")
        self.owner_trial = trial, send
        self.acknowledged = False
        if not send:
            rest = dict(hints)
            rest.pop("untrusted_public_examples")
            if rest:
                packet["untrusted_context"] = rest
            else:
                packet.pop("untrusted_context")

    def owner_done(self, status):
        if self.owner_trial:
            trial, send = self.owner_trial
            self.context.close(trial, send and self.acknowledged, status == "passed")
            self.owner_trial = None

    def bid(self, category, role, kind):
        """Shrunk progress per role and conjecture family. No inferred test ownership."""
        key = (category, role, kind)
        return 2 * self.rewards[key] / (2 + self.counts[key]) + 0.4 / math.sqrt(
            1 + self.counts[key]
        )

    def recipient(self, jobs, category):
        """One peer card per wave. Prefer a repairer until role evidence shifts."""

        def rank(i):
            job = jobs[i]
            key = category, job.role
            prior = 1.0 if job.role == "repair" else 0.8
            return (prior + self.progress[key]) / (2 + self.received[key])

        return max(range(len(jobs)), key=rank)

    def plan(self, router, category, parent, anchor, batches, values, plans):
        self.pending = None
        if not batches:
            return {}
        # The model/task/action prior is populated only by the existing final
        # revision gate. Current-epoch bids may use comparable partial progress.
        profile = router.table.get(router.key(category), {})
        # Evaluate interface competence separately from solving a task. A
        # transport failure should reduce demand for extra worker slots.
        adapter = getattr(self.s, "continual", None)
        language = "worker-lean" if self.s.path.endswith(".lean") else "worker-py"
        samples = (
            [
                r["status"]
                for r in adapter.profile.rows
                if r["kind"] == language and r["choice"] in ("body", "lines")
            ][-32:]
            if adapter
            else []
        )
        channel = getattr(self.s, "channel", None)
        use_wire = bool(self.control and channel and getattr(self.s, "stage_preview", False)
                        and language == "worker-py" and not getattr(self.s, "expected", None)
                        and (channel.ok or channel.bad))
        count = len(samples)
        good = samples.count("valid")
        if use_wire:
            good = sum(channel.ok.values())
            count = good + sum(channel.bad.values())
        delivery = (1 + good) / (2 + count)
        pressure = max(0, 0.75 - delivery) * min(1, count / 6)
        menu = {}
        for action, jobs in batches.items():
            n, w, cost = profile.get(action, (0, 0, 0))
            bids = []
            if action in plans:
                for job, probe in zip(jobs, plans[action].probes, strict=True):
                    bids.append(self.bid(category, job.role, probe.kind))
            strength = (w + 1) / (n + 2)
            # Router already priced its verified action prior. Use it as the
            # baseline and price the residual role-specific evidence only.
            offset = 0.10 * (sum(bids) / len(bids) - 0.4) if bids else 0
            penalty = pressure * len(jobs)
            modes = []
            if use_wire:
                penalty = 0
                for job in jobs:
                    mode = channel.choose(job.role, single=len(jobs) == 1)
                    modes.append(mode)
                    n_mode = channel.ok[mode] + channel.bad[mode]
                    reliability = (1 + channel.ok[mode]) / (2 + n_mode)
                    penalty += max(0, 0.75 - reliability) * min(1, n_mode / 4)
            values[action] += offset - 0.4 * penalty
            menu[action] = {
                "observations": n,
                "mean_tokens": cost // max(1, n),
                "reliability": round(strength, 4),
                "bids": bids,
                "channels": modes,
            }
        self.s.record(
            "competence",
            category=category,
            options=menu,
            delivery=delivery,
            samples=count,
            source="draft" if use_wire else "profile",
        )
        available = 0
        for jobs in batches.values():
            for job in jobs:
                available |= mask(job.context.get("possible_issues", {}))
        seed = Graph(max(values, key=values.get), available)
        pool = variants(seed, self.elites.values(), batches, available)
        open_cases = residual(self.s.evidence, anchor)
        if self.control:
            self.conjectures.price(self.s, category, open_cases, batches, values,
                                   plans, profile.get("pair", (0,))[0])
        niche = (
            parent,
            category,
            len(open_cases) > 1 if open_cases else False,
        )
        hierarchy = getattr(self.s, "hierarchy", None)
        prior = hierarchy.prior(category) if hierarchy else Counter()
        choices = {}
        sizes = {}
        explored = 0
        for action, jobs in batches.items():
            common = available
            for job in jobs:
                common &= mask(job.context.get("possible_issues", {}))
            feasible = {
                Graph(action, g.edges & common) for g in pool if g.action == action
            }

            explored += len(feasible)
            recipient = (
                self.recipient(jobs, category)
                if self.addressed and common & 1
                else None
            )

            def targeted(bits, i, recipient=recipient):
                return bits if recipient is None or i == recipient else bits & ~1

            def score(g, jobs=jobs, targeted=targeted):
                key = (niche, g)
                count = self.visits[key]
                sizes[g] = sum(
                    len(
                        json.dumps(
                            {
                                field: job.context["possible_issues"][field]
                                for bit, field in CARDS.items()
                                if targeted(g.edges, i) & bit
                            },
                            ensure_ascii=False,
                        ).encode()
                    )
                    - 2
                    for i, job in enumerate(jobs)
                )
                support = prior[g.action, g.edges]
                return (
                    self.utility[key] / (1 + count)
                    + 0.16 / math.sqrt(1 + count)
                    + 0.035 * g.edges.bit_count()
                    + 0.03 * (self.elites.get(niche) == g) / (1 + count)
                    - sizes[g] / 8192
                    + 0.2 * support / (1 + support + count)
                )

            winner = max(feasible, key=lambda g: (score(g), g.edges))
            bonus = score(winner) - 0.16
            if (
                not self.control
                and action == "pair"
                and open_cases
                and len(open_cases) > 1
                and action in plans
                and len({p.kind for p in plans[action].probes}) > 1
            ):
                # Limited exploration only when different conjectures compete
                # for an actual multi-obligation failure.
                bonus += 0.18 / (1 + self.visits[niche, winner])
            values[action] += bonus
            choices[action] = (niche, winner, category, anchor, plans.get(action))
            batches[action] = [
                restrict(j, targeted(winner.edges, i)) for i, j in enumerate(jobs)
            ]
        self.s.record(
            "graph-menu",
            parent=parent,
            candidates=explored,
            inherited=sum(prior.values()),
            proposed_bytes={a: sizes[v[1]] for a, v in choices.items()},
            parents=len(self.elites),
            open_cases=len(open_cases) if open_cases is not None else None,
            edges={a: v[1].edges for a, v in choices.items()},
        )
        return choices

    def dispatch(self, choice, jobs):
        niche, g, category, anchor, plan = choice
        trial = None
        selected = g.edges
        if selected:
            bit = selected & -selected
            trial, send = self.context.assign(CARDS[bit])
            if not send:
                selected ^= bit
        roles = [j.role for j in jobs]
        routed = [restrict(j, selected) for j in jobs]
        expected = [
            {
                field: card["actor"]
                for field, card in j.context.get("possible_issues", {}).items()
                if field in CARDS.values()
            }
            for j in routed
        ]
        self.pending = (
            niche,
            Graph(g.action, selected),
            category,
            anchor,
            plan,
            roles,
            trial,
            len(self.s.trace),
            expected,
        )
        self.s.record(
            "graph-dispatch",
            action=g.action,
            edges=selected,
            roles=roles,
            targets=[mask(p) for p in expected],
        )
        return routed

    def finish(self, rows, feedback, tokens):
        if not self.pending:
            return
        niche, g, category, anchor, plan, roles, trial, start, expected = self.pending
        self.pending = None
        trace = self.s.trace[start:]
        packets = {e["actor"]: {} for e in trace if e["kind"] == "delivery"}
        for e in trace:
            if e["kind"] == "exchange-input" and e["actor"] in packets:
                packets[e["actor"]][e["edge"]] = e["source"]
        if trial:
            channel, _, _ = self.context.pending[trial]
            self.context.close(
                trial,
                any(channel in p for p in packets.values()),
                any(r and r.passed for r in rows),
            )
        if (
            len(rows) != len(roles)
            or not feedback.allowed(anchor.actor)
            or any(
                not r
                or not feedback.allowed(r.actor)
                or r.actor not in packets
                or packets[r.actor] != expected[i]
                or not all(feedback.allowed(a) for a in packets[r.actor].values())
                for i, r in enumerate(rows)
            )
        ):
            self.s.record("graph-censored", reason="incomplete-or-private")
            return
        if feedback.ledger and feedback.ledger.unstable.intersection(
            feedback.search.checks
        ):
            self.s.record("graph-censored", reason="unstable-panel")
            return
        parent = residual(feedback, anchor)
        gains = []
        children = []
        for row in rows:
            outcome = feedback.compare(anchor, row)
            if outcome in {"unknown", "unavailable"}:
                self.s.record("graph-censored", reason="incomparable")
                return
            if parent is not None:
                check = feedback.search.checks[0]
                child = evidence(feedback.ledger, check, row.source)
                if child is None:
                    self.s.record("graph-censored", reason="unstable-panel")
                    return
                base = feedback.ledger.baseline[check].failed
                children.append(child)
                gain = child < parent and child < base
            else:
                gain = outcome == "passed"
            gains.append(
                1
                if gain and row.passed
                else 0.5
                if gain
                else -0.5
                if outcome == "regression"
                else 0
            )
        if self.control and g.action == "pair":
            self.conjectures.observe(self.s, parent, children)
        if plan:
            for role, probe, gain in zip(roles, plan.probes, gains, strict=True):
                key = category, role, probe.kind
                self.counts[key] += 1
                self.rewards[key] += gain
        value = max(gains) - min(0.3, tokens / 30000)
        if self.addressed:
            for role, packet, gain in zip(roles, expected, gains, strict=True):
                if "peer_evidence" in packet:
                    self.received[category, role] += 1
                    self.progress[category, role] += gain
                    self.s.record("peer-result", role=role, gain=gain)
        if value > 0 and getattr(self.s, "hierarchy", None):
            for row, gain, packet in zip(rows, gains, expected, strict=True):
                if gain == 1:
                    self.s.hierarchy.nominate(
                        row.source, row.actor, Graph(g.action, mask(packet)), category
                    )
        key = niche, g
        self.visits[key] += 1
        self.utility[key] += value
        previous = self.elites.get(niche)
        if value > 0 and (
            not previous
            or self.utility[key] / self.visits[key]
            > self.utility[niche, previous] / self.visits[niche, previous]
        ):
            self.elites[niche] = g
        self.s.record(
            "graph-credit",
            action=g.action,
            edges=g.edges,
            gains=gains,
            tokens=int(tokens),
            value=value,
        )
