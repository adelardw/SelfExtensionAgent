"""Edit-local coevolution. Select whole plans, keep authority and mandatory checks outside the search."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import product

from .action_policy import Room

# Bits: T branch, R derive, C expanded, M recall, V challenge, E reconstruct, B deep.
Genome = tuple[int, ...]
SPACE = tuple(product((0, 1), repeat=7))
GAINS = {"passed": 4, "more_checks": 2, "fewer_failures": 1}
LOSSES = {"regression": -3, "stalled": -1, "repeat": -2}


@dataclass(frozen=True)
class Trial:
    parent: str
    role: str
    genome: Genome
    reward: int | Fraction


def group_value(verdicts):
    """Mean over all assigned slots. Missing evidence invalidates the comparison."""
    values = [GAINS.get(v, LOSSES.get(v)) for v in verdicts]
    if not values or None in values:
        return None
    return Fraction(sum(values), len(values))


def candidates(parents):
    """Elitism, every one-bit mutation, then single-cut recombination."""
    pool = set(parents)
    for x in parents:
        pool.update(x[:i] + (1 - x[i],) + x[i + 1 :] for i in range(7))
        for y in parents:
            pool.update(x[:i] + y[i:] for i in range(1, 7))
    return sorted(pool)


def distance(x, y):
    return sum(a != b for a, b in zip(x, y, strict=True))


class Joint:
    """One epoch. Only scalar evidence crosses groups. Never executes model text."""

    def __init__(self, search):
        from .diversity import Portfolio

        self.s = search
        config = getattr(getattr(search.o, "harness", None), "config", {})
        self.diversity = (
            Portfolio()
            if config.get("swarm_diversity", config.get("interactive_swarm", False))
            is True
            else None
        )
        self.trials = []
        self.lineage = {}
        self.plans = {}
        self.wave = None
        self.tickets = []
        self.owner = None
        self.epoch = None
        self.probes = 2
        self.audits = {}
        self.compact = (
            self.diversity is not None
            and config.get("swarm_compact_edit", True) is True
        )
        self.structural = self.compact and config.get("swarm_structural_proof", True) is True
        from .branch_archive import Archive

        self.archive = (
            Archive()
            if (
                config.get("swarm_branch_archive", False) is True
                and config.get("swarm_exchange") == "auto"
                and getattr(search, "repair_ledger", False)
            )
            else None
        )
        from .hypothesis_game import Allocation

        self.allocation = (
            Allocation()
            if self.archive and config.get("swarm_hypothesis_game") is True
            else None
        )
        option = config.get("swarm_case_witness")
        self.witnesses = (
            option if self.archive and (option is True or option == "fixed") else False
        )
        from .collective_policy import CollectivePolicy

        mode = config.get("swarm_collective")
        self.collective = CollectivePolicy(search, mode) if mode and self.allocation else None
        self.local_attempts = 0
        self.failed_tactics = []

    def select(self, parent, role, *, retry=False, multi=False, topology=None):
        room = Room.read(self.s.o)
        scarce = room.tokens < 9000 or room.workers < 2 or room.seconds < 40
        independent = role in {"reason", "implement"}
        rethink = retry or independent
        seed = (
            int(multi and not scarce),
            int(rethink),
            int(not independent),
            int(not independent),
            int(retry or multi),
            int(rethink),
            int(not scarce and rethink),
        )
        # A lineage can carry a different solution from the team champion.
        history = self.trials[-32:]
        # Group selection must not count both the arm mean and each member again.
        if role == "group":
            history = [t for t in history if t.role == "group"]
        group = [r for r in history if r.parent == parent]
        local = [r for r in group if r.role == role]
        # A child inherits its own failed parent's search state. Neighbours
        # can contribute scalar scores, never another branch's private text.
        if parent in self.lineage:
            seed = tuple(
                seed[i] if i in (0, 1, 6) else self.lineage[parent][i] for i in range(7)
            )
        parents = [seed]
        hierarchy = getattr(self.s, "hierarchy", None)
        inherited = []
        if hierarchy and hierarchy.stage and role != "owner" and self.s.stage_preview:
            inherited = [tuple(map(int, row["genes"])) for row in hierarchy.hints[-8:]]
            parents.extend(inherited)
        if topology is not None and self.wave:
            parents.append(self.wave)
        if parent in self.lineage:
            parents.append(self.lineage[parent])
        for rows in (history, group, local):
            if rows:
                parents.append(max(rows, key=lambda t: t.reward).genome)
                # Preserve a cheaper parent when the high-scoring one uses a
                # pair, deeper reasoning or the larger generation allowance.
                parents.append(max(rows, key=lambda t: t.reward - sum(t.genome)).genome)
        pool = candidates(set(parents))
        if topology is not None:
            pool = sorted({(topology, *g[1:]) for g in pool})
        if scarce:
            pool = sorted(
                {(g[0] if topology is not None else 0, *g[1:6], 0) for g in pool}
            )

        def score(g):
            # Kernel on joint plans, no fictitious measurements of individual genes.
            merit = -distance(g, seed)
            if topology is not None and self.wave:
                merit -= sum(g[i] != self.wave[i] for i in (4, 6))
            for row in history:
                weight = (
                    1
                    + (row.parent == parent)
                    + (row.parent == parent and row.role == role)
                )
                merit += weight * row.reward * max(0, 3 - distance(g, row.genome))
            if inherited:
                # Advisory only. Reprice the joint genome under current constraints.
                merit += sum(max(0, 3-distance(g,p)) for p in inherited) / len(inherited)
            return merit

        winner = max(pool, key=lambda g: (score(g), -distance(g, seed), g))
        # Cold-start experiment: use at most one supported step on an exact
        # tie. Never change a strict win, owner choice or feasible set.
        if inherited and not history and not scarce and winner == seed:
            supported = {
                g for g in inherited
                if g in pool and distance(g, seed) == 1 and score(g) == score(seed)
            }
            if len(supported) == 1:
                winner = next(iter(supported))
                self.s.record("joint-inherited-tie", role=role, distance=1)
        self.s.record(
            "joint-plan",
            parent=parent,
            role=role,
            genome=list(winner),
            candidates=len(pool),
            parents=len(set(parents)),
            inherited=len(inherited),
            local=len(local),
            group=len(group),
            team=len(history),
            scarce=scarce,
            merit=float(score(winner)),
        )
        return winner

    def price(self, parent, anchor, values, retry):
        self.wave = self.select(
            parent, "group", retry=retry, multi=len(self.s.checks) - anchor.checks > 1
        )
        if "pair" in values:
            values["pair"] += 0.12 if self.wave[0] else -0.09
        if self.wave[5] and "independent" in values:
            values["independent"] += 0.12

    def ordered_checks(self, actor, checks):
        g = self.plans.get(actor)
        if not g or not g[4]:
            return checks
        if self.diversity:
            from .diversity import matrix, order

            rows = matrix(checks, self.s.contract_checks, self.s.evidence)
            ranking = order(checks, rows)
            self.s.record(
                "diverse-checks",
                actor=actor,
                examples=len(rows),
                changed=ranking != list(checks),
                count=len(ranking),
            )
            return ranking
        failures = [labels for _, labels in self.s.contract_checks.values()]
        return sorted(checks, key=lambda k: -sum(k in failed for failed in failures))

    def prepare(self, parent, anchor, jobs):
        self.tickets = []
        out = []
        occupied = set()
        for job in jobs:
            g = self.select(
                parent,
                job.role,
                retry=bool(self.trials),
                multi=len(self.s.checks) - anchor.checks > 1,
                topology=int(len(jobs) > 1),
            )
            self.tickets.append((parent, job.role, g))
            if self.diversity:
                job = self.diversity.worker(self.s, anchor, job, occupied)
                out.append(replace(job, effort="medium" if g[1] else "low"))
                continue
            instruction = job.instruction + (
                " Work backwards from the invariant."
                if g[1]
                else " Trace the first failing operation."
            )
            instruction += (
                " Rebuild the smallest incorrect unit from its contract."
                if g[5]
                else " Prefer a minimal local change."
            )
            out.append(
                replace(
                    job, instruction=instruction, effort="medium" if g[1] else "low"
                )
            )
        return out

    def bind(self, parent, node):
        for owner, role, g in self.tickets:
            if owner == parent and role == node.mode:
                self.plans[node.id] = g
                break

    def reset(self, path, revision):
        if self.epoch != (path, revision):
            if self.collective:
                self.collective.close()
            self.__init__(self.s)
            self.epoch = (path, revision)

    def root(self, path, revision, retry):
        self.reset(path, revision)
        self.owner = self.select("main", "owner", retry=retry)
        return self.owner

    def owner_result(self, status):
        if self.collective:
            self.collective.owner_done(status)
        if self.owner is not None:
            self.observe("main", "owner", "main", self.owner, status)
            self.owner = None

    def filter(self, actor, payload):
        g = self.plans.get(actor)
        if not g:
            return payload
        packet = dict(payload)
        if not g[2]:
            for key in ("api", "observed_definitions", "excerpts", "reference"):
                packet.pop(key, None)
        if not g[3]:
            for key in ("untrusted_examples", "swarm_graph"):
                packet.pop(key, None)
            issues = dict(packet.get("possible_issues", {}))
            issues.pop("prior_failures", None)
            if isinstance(issues.get("observed_failure"), dict):
                clue = dict(issues["observed_failure"])
                clue.pop("previous", None)
                issues["observed_failure"] = clue
            if issues:
                packet["possible_issues"] = issues
            else:
                packet.pop("possible_issues", None)
        return packet

    def outcome(self, results, feedback):
        if not self.tickets or len(results) != len(self.tickets):
            self.tickets = []
            self.wave = None
            return
        for row, ticket, verdict in zip(
            results, self.tickets, feedback.last["outcomes"], strict=True
        ):
            if row:
                parent, role, g = ticket
                if row.actor not in self.plans:
                    continue
                self.observe(parent, role, row.actor, g, verdict)
        reward = group_value(feedback.last["outcomes"])
        if (
            self.wave
            and reward is not None
            and all(r and r.actor in self.plans for r in results)
        ):
            parent = self.tickets[0][0]
            actual = (int(len(results) > 1), *self.wave[1:])
            self.trials.append(Trial(parent, "group", actual, reward))
            self.s.record(
                "joint-outcome",
                actor=parent,
                parent=parent,
                role="group",
                genome=list(actual),
                outcome="mean",
                reward=float(reward),
                members=len(results),
            )
        self.wave = None
        self.tickets = []

    def observe(self, parent, role, actor, g, verdict):
        reward = GAINS.get(verdict, LOSSES.get(verdict))
        if reward is None:
            return
        if role != "group":
            self.lineage[actor] = g
        self.trials.append(Trial(parent, role, g, reward))
        self.s.record(
            "joint-outcome",
            actor=actor,
            parent=parent,
            role=role,
            genome=list(g),
            outcome=verdict,
            reward=reward,
        )

    async def probe(self, actor, source):
        """For ambiguous clean drafts repeat the public check in a new preview.
        Never waive checks, never treat a repeat as independent confirmation.
        """
        g = self.plans.get(actor)
        s = self.s
        if not g or not g[4] or not self.probes or not s.current():
            return True
        from .recovery_cost import Quote

        if (
            s.router.recovery.select(
                "local", {"local": 0.65}, {"local": Quote(0, 0, 8, 0)}
            )
            != "local"
        ):
            return True
        self.probes -= 1
        ordered = self.ordered_checks(actor, s.checks)
        name = ordered[0]
        if self.diversity:
            name = min(ordered, key=lambda k: self.audits.get(k, 0))
            self.audits[name] = self.audits.get(name, 0) + 1
        from src.security.integrity import require_integrity

        require_integrity()
        result = await s.o.control.call(
            lambda: s.o.ws.preview_candidate(
                name,
                s.path,
                s.materialize(source),
                **({"expected": s.expected} if s.expected else {}),
            )
        )
        stable = (
            s.current()
            and result.get("ok") is True
            and not result.get("timed_out")
            and not result.get("denied")
            and not result.get("truncated")
            and result.get("exit_code", 0) == 0
        )
        s.record("joint-stability", actor=actor, check=name, stable=stable)
        return stable
