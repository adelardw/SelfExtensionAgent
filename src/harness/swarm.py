"""Experimental, serial, verifier-driven coordination on immutable artifact IDs.

Only the trusted verifier declares scopes and external dependencies. Worker
callbacks see scoped IDs, never the global state, authority or other inboxes.
"""

from dataclasses import asdict, dataclass, field

from .memory import Experience, Recall
from .recovery import TransientFailure, fingerprint


class Groups:
    def __init__(self, names):
        self.parent = {k: k for k in names}
        self.size = dict.fromkeys(self.parent, 1)

    def root(self, k):
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def join(self, edge):
        if not edge or any(k not in self.parent for k in edge):
            raise ValueError("invalid scope")
        a = self.root(edge[0])
        for k in edge[1:]:
            b = self.root(k)
            if a == b:
                continue
            if self.size[a] < self.size[b]:
                a, b = b, a
            self.parent[b] = a
            self.size[a] += self.size[b]

    def blocks(self):
        blocks = {}
        for k in self.parent:
            blocks.setdefault(self.root(k), []).append(k)
        return tuple(map(tuple, blocks.values()))


@dataclass(frozen=True)
class Issue:
    scope: tuple[str, ...]
    evidence: str
    needs: tuple[str, ...] = ()
    counterexample: str = ""


@dataclass(frozen=True)
class Turn:
    epoch: int
    ticket: int
    actor: str
    target: str
    team: tuple[str, ...]
    mode: str
    effort: str
    context: tuple[tuple[str, str], ...]
    evidence: str
    route: tuple[int, ...]
    memory: Recall = field(default_factory=Recall)


class _Paused(Exception):
    pass


class Swarm:
    """One trusted coordinator per immutable contract. Each call consumes a slot."""

    def __init__(
        self,
        initial,
        *,
        budget,
        grants=None,
        owners=None,
        epoch=1,
        journal=None,
        run_id=None,
        contract=None,
        family=None,
        learn=False,
        retries=1,
        policy="adaptive",
        memory=None,
    ):
        if not initial or type(budget) is not int or budget < 1:
            raise ValueError("need a nonempty assembly and at least one check")
        if (
            type(retries) is not int
            or retries < 0
            or policy not in {"adaptive", "fixed"}
        ):
            raise ValueError("invalid recovery policy")
        if learn and (not family or journal is None or policy == "fixed"):
            raise ValueError("learning requires a versioned adaptive journal")
        self.retry_limit, self.policy = retries, policy
        self.journal, self.run_id = journal, run_id
        self.learn = learn
        self.family = (family or contract, epoch)
        self.limit, self.used, self.cursor = budget, 0, 0
        self.tape, self.prior, self.done = [], {}, False
        self.last = None
        self.outcomes = {}
        self.started = False

        self.state = dict(initial)
        self.owners = dict(owners) if owners is not None else {k: k for k in initial}
        if self.owners.keys() != self.state.keys() or not all(
            isinstance(k, str) and k
            for k in (*self.owners.values(), *self.state.values())
        ):
            raise ValueError("expected one owner per artifact and nonempty IDs")
        self.groups = Groups(initial)
        self.epoch, self.left = epoch, budget
        self.grants = (
            None if grants is None else {k: frozenset(v) for k, v in grants.items()}
        )
        self.events = []
        self.pending = {}
        self.finished = False
        self.history = {}
        self.tickets = 0

        self.experience = None
        if memory is not None:
            if not family or journal is None or learn:
                raise ValueError(
                    "typed memory requires a journal, family and legacy learning off"
                )
            memory.validate(initial)
            self.experience = Experience(memory, self.family, self.owners, self.grants)
        if journal is not None:
            if not contract:
                raise ValueError("versioned contract required")
            key = fingerprint(
                [
                    1,
                    contract,
                    self.family,
                    list(initial.items()),
                    self.owners,
                    budget,
                    None
                    if grants is None
                    else {k: sorted(v) for k, v in self.grants.items()},
                    retries,
                    learn,
                    policy,
                    *([memory.identity()] if memory else []),
                ]
            )
            self.used, self.tape, self.prior, self.done = journal.open(
                run_id,
                key,
                self.family,
                learn,
                space=self.experience.space if memory else None,
            )
            if not len(self.tape) <= self.used <= budget:
                raise ValueError("invalid replay counters")
            self.left -= self.used
            if self.experience:
                self.experience.rows.extend(self.prior["memory"])

    def _credits(self):
        if not self.learn or not self.last:
            return []
        prefix = fingerprint(self.family) + "/"
        self.outcomes[self.last[1]] = True
        return [(prefix + k, v) for k, v in self.outcomes.items()]

    def _invoke(self, fn, arg, kind, current, reserve=0):
        packet = asdict(arg) if kind == "worker" else arg
        if kind == "worker" and not self.experience:
            packet.pop("memory")
        sig = fingerprint([kind, packet])
        if self.cursor < len(self.tape):
            expected, value, self.virtual_used = self.tape[self.cursor]
            if expected != sig:
                raise ValueError("divergent replay")
            self.cursor += 1
            if kind == "check" and isinstance(value, dict):
                return Issue(
                    tuple(value["scope"]),
                    value["evidence"],
                    tuple(value["needs"]),
                    value.get("counterexample", ""),
                )
            return value
        while (
            self.left > reserve
            and self.used - len(self.tape) <= self.retry_limit
            and current()
        ):
            if self.journal:
                self.journal.reserve(self.run_id, self.used, self.limit, len(self.tape))
            self.used += 1
            self.left -= 1
            try:
                reply = fn(arg)
            except TransientFailure:
                self.events.append(("retry", kind, self.used))
                if self.used - len(self.tape) > self.retry_limit:
                    break
                continue
            if not current() or (kind == "check" and reply is None):
                break
            if (
                kind == "worker"
                and reply is not None
                and (not isinstance(reply, str) or not reply)
            ):
                raise ValueError("expected an opaque artifact ID")
            if kind == "check" and reply is not True and not isinstance(reply, Issue):
                raise TypeError("ambiguous failure")
            done = kind == "check" and reply is True
            value = asdict(reply) if isinstance(reply, Issue) else reply
            records = []
            if self.experience and kind == "check":
                records = self.experience.capture(self.state, None if done else reply)
            self.virtual_used = self.used
            self.tape.append([sig, value, self.used])
            self.cursor += 1
            if self.journal:
                self.journal.commit(
                    self.run_id,
                    self.used,
                    self.tape,
                    done=done,
                    credits=self._credits() if done else (),
                    experiences=[(self.experience.space, r) for r in records],
                )
            return reply
        raise _Paused

    def _remaining(self):
        return self.left + len(self.tape) - self.cursor

    def _report(self, issue):
        keys = issue.scope
        if not keys or len(set(keys)) != len(keys) or not issue.evidence:
            raise ValueError("verifier must supply a scoped witness")
        if not self.state.keys() >= set(keys + issue.needs):
            raise ValueError("unknown artifact")
        self.groups.join(keys)
        self.tickets += 1
        tid = self.tickets
        parents = tuple(
            sorted({self.history[k] for k in keys + issue.needs if k in self.history})
        )
        for k in keys:
            self.history[k] = tid
        self.pending[tid] = issue
        self.events.append(("open", tid, keys, parents))
        return tid, parents

    def solve(self, verify, worker, *, current=lambda: True):
        """verify returns True, an Issue, or None. Only True releases a snapshot.
        worker returns a new candidate ID for its own axis or None to abstain.
        """
        if self.started:
            raise ValueError("start a fresh epoch")
        self.started = True
        try:
            return self._drive(verify, worker, current)
        except _Paused:
            self.events.append(("paused", self.used))
            return None

    def _drive(self, verify, worker, current):
        stalls = {}
        while self._remaining() and current():
            snapshot = self.state.copy()
            verdict = self._invoke(verify, snapshot.copy(), "check", current)
            if not current():
                break
            if self.experience:
                self.experience.rows.extend(
                    self.experience.capture(
                        snapshot, None if verdict is True else verdict
                    )
                )
            self.events.append(("check", self.epoch, verdict))
            if verdict is True:
                for tid in self.pending:
                    self.events.append(("ack", tid, self.epoch))
                self.pending.clear()
                self.finished = True
                return snapshot
            if verdict is None:
                break
            if not isinstance(verdict, Issue):
                raise TypeError("ambiguous failure")
            tid, parents = self._report(verdict)
            scope = verdict.scope
            team = tuple(dict.fromkeys(self.owners[k] for k in scope))
            signature = (frozenset(scope), verdict.evidence)
            retry = stalls.get(signature, 0)
            stalls[signature] = retry + 1
            key = fingerprint([scope, verdict.needs, verdict.evidence, len(team)])
            if self.last:
                previous, strategy = self.last
                self.outcomes[strategy] = previous != key
            learned = fingerprint([key, "reason"])
            w, l = self.prior.get(learned, [0, 0])
            use_prior = (
                not retry
                and w > l
                and self.limit - self.virtual_used >= 1 + 2 * len(scope)
            )
            context = {}
            joint = []
            if self.experience:
                joint = self.experience.joint(verdict, snapshot)
                for k in scope:
                    deps = self.experience.spec.interfaces[k].needs
                    if set(deps) <= set(scope + verdict.needs):
                        context[k] = self.experience.recall(
                            k, snapshot, len(team), joint
                        )
                if not retry and self.limit - self.virtual_used >= 1 + 2 * len(scope):
                    use_prior = (
                        bool(context)
                        and len(context) == len(scope)
                        and all(
                            hint.procedure == "reason"
                            and hint.partners == team
                            and not hint.artifact
                            for hint in context.values()
                        )
                    )
            if use_prior:
                self.events.append(("recall", tid, w, l))
            if retry:
                self.events.append(("root", tid, parents))
            # The root can revise the strategy but cannot change the verifier.
            revise = self.policy == "adaptive" and (
                use_prior or (retry and (self.last is None or self.last[1] != learned))
            )
            mode = "reason" if revise else "repair"
            self.last = (key, fingerprint([key, mode]))
            effort = "high" if revise else ("medium" if len(team) > 1 else "low")
            visible = tuple(dict.fromkeys(scope + verdict.needs))
            required = 1 + len(scope) * (2 if revise else 1)
            if self._remaining() < required and self.cursor == len(self.tape):
                break
            if self.grants is not None and any(
                not set(visible) <= self.grants.get(actor, set()) for actor in team
            ):
                self.events.append(("denied", tid))
                break
            # One coherent snapshot for all proposals, then a targeted review
            # pass over peers' proposals. No worker may mutate another's value.
            staged = snapshot.copy()
            for phase in [mode, "review"] if revise else [mode]:
                packet = tuple((k, staged[k]) for k in visible)
                for k in scope:
                    if not current():
                        return None
                    hint = context.get(k, Recall())
                    if self.experience and phase == "review" and k in context:
                        hint = self.experience.recall(k, dict(packet), len(team), joint)
                    turn = Turn(
                        self.epoch,
                        tid,
                        self.owners[k],
                        k,
                        team,
                        phase,
                        effort,
                        packet,
                        verdict.evidence,
                        parents,
                        hint,
                    )
                    self.events.append(("turn", turn))
                    required -= 1
                    answer = self._invoke(worker, turn, "worker", current, required)
                    if self.experience:
                        if (
                            answer
                            and k in context
                            and self.experience.veto(k, dict(packet), answer)
                        ):
                            self.events.append(("rejected", tid, k))
                            continue
                        self.experience.proposed(turn, answer)
                    if answer is not None:
                        staged[k] = answer
            if not current():
                break
            if joint and any(
                r["ref"] == fingerprint([staged[k] for k in scope]) for r in joint
            ):
                self.events.append(("rejected_group", tid, scope))
                continue
            self.state = staged
        return None
