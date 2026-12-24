"""Rebuild revoked DAG receipts through the normal owner check path."""


class RecoveryChain:
    def __init__(self, graph, search):
        self.graph = graph
        self.search = search
        self.pending = set()
        self.blocked = {}
        self.scheduled = {}
        self.failed_inputs = {}
        self.needs = {k: set(spec["needs"]) for k, spec in graph.plan.items()}
        self.capture()

    def capture(self):
        # graph.end can physically remove descendants. Keep the edges before
        # that happens, including dependencies inferred from module imports.
        rows = getattr(self.graph, "nodes", ())
        index = {n["id"]: n["name"] for n in rows}
        for n in rows:
            name = n["name"]
            if name in self.needs:
                self.needs[name] = set(self.graph.plan[name]["needs"]) | {
                    index[key]
                    for key in n["needs"]
                    if index.get(key) in self.needs and index[key] != name
                }

    def closure(self, roots, *, upstream=False):
        result = set(roots)
        while True:
            size = len(result)
            for k, deps in self.needs.items():
                if upstream and k in result:
                    result.update(deps)
                elif not upstream and result.intersection(deps):
                    result.add(k)
            if len(result) == size:
                return result

    def invalidate(self, names, *, failed=False):
        graph = self.graph
        roots = set(names).intersection(graph.plan)
        if not roots:
            return
        affected = self.closure(roots)
        self.pending.update(affected)
        graph.ws.passed.difference_update(affected)
        graph.ws.verified_revision = -1
        self.search.attempted.difference_update(affected)
        if failed:
            self.blocked.update(dict.fromkeys(roots, graph.ws.revision))
        self.search.record(
            "chain-invalidate",
            roots=sorted(roots),
            failed=failed,
            affected=[k for k in graph.plan if k in affected],
        )

    def observe(self, name, result, ticket=None):
        g = self.graph
        self.capture()
        if name not in g.plan:
            return
        if result.get("ok") is False or (
            name in self.pending and self.pending.intersection(self.needs[name])
        ):
            self.invalidate([name], failed=True)
            if ticket and ticket[1]["name"] == name:
                self.failed_inputs[name] = ticket[1]["files"]
            return
        if name not in self.pending:
            return
        key = g.observed.get(name)
        if (
            result.get("ok") is True
            and name in g.ws.passed
            and key
            and key[0] == g.ws.revision
            and key[1] in g.valid()
        ):
            self.pending.remove(name)
            self.blocked.pop(name, None)
            self.failed_inputs.pop(name, None)
            self.search.record("chain-restored", check=name)
        else:
            self.invalidate([name], failed=True)

    def packet(self):
        plan = self.graph.plan
        return {
            "recheck": [k for k in plan if k in self.pending],
            "repair_before_retry": [
                k for k in plan if self.blocked.get(k) == self.graph.ws.revision
            ],
        }

    def next_check(self, reads, task, steering):
        g = self.graph
        if g.damaged or not self.pending:
            return
        active = g._active(g.valid())
        # Expand upstream for a missing prerequisite, including a shared ancestor
        # lost while rebuilding a second branch. Never manufacture a pass.
        missing = (
            self.closure(self.pending, upstream=True) - active.keys() - self.pending
        )
        if missing:
            self.invalidate(missing)
        for k in g.plan:
            if (
                k not in self.pending
                or self.blocked.get(k) == g.ws.revision
                or self.scheduled.get(k) == g.ws.revision
                or self.pending.intersection(self.needs[k])
            ):
                continue
            ticket = g.begin({"name": k}, reads, task, steering)
            if ticket and (
                k not in self.failed_inputs
                or ticket[1]["files"] != self.failed_inputs[k]
            ):
                return k

    def schedule(self, name):
        self.scheduled[name] = self.graph.ws.revision
        self.search.record("chain-recheck", check=name)


def rescue_scope(search):
    """Return fanout only when this stage can use shared public evidence."""
    if not getattr(search, "stage_preview", False):
        return 0
    cfg = search.o.harness.config
    if (
        cfg.get("swarm_chain", True) is not True
        or not search.joint.collective.control
        or cfg.get("swarm_rescue", True) is not True
        or search.expected
        or not search.current()
        or search.o.control.version()
        or search.o.control.pending
        or search.o.scheduler.harnesses.enabled
        or not search.evidence
        or not search.evidence.archive
        or len(search.checks) != 1
        or search.passing
    ):
        return 0
    name = search.checks[0]
    return sum(name in spec["needs"] for spec in search.hierarchy.graph.plan.values())


def reserve(search, source):
    """Give the third attempt a new evidence packet after two unproductive calls."""
    marginal = getattr(search, "marginal", None)
    if not marginal or marginal.dispatched < 2 or not rescue_scope(search):
        return False
    feedback = search.evidence
    name = search.checks[0]
    ledger = feedback.ledger
    if not ledger or name not in feedback.seeded or name in ledger.unstable:
        return False
    base = ledger.baseline[name]
    if not base.cases or not base.failed:
        return False
    # Retain ordinary depth-first refinement while any child has a strict gain.
    if any(
        (row := samples.get(name)) and base.compatible(row) and row.failed < base.failed
        for draft, samples in ledger.rows.items()
        if draft not in feedback.incomplete
    ):
        return False
    from .case_witness import observed

    return any(not row["passed"] for row in observed(feedback, source, "reserve"))


async def rescue(search, source):
    """One bounded reconstruction only for a failing prerequisite with dependents."""
    from .case_witness import observed

    blocked = rescue_scope(search)
    if not blocked or not search.capacity():
        return None
    name = search.checks[0]
    rows = observed(search.evidence, source, "reconstruct")
    if not rows or not any(not row["passed"] for row in rows):
        return None
    search.record("chain-rescue", check=name, blocked=blocked, examples=len(rows))
    # No worker implementation or diagnostic output, no new tools or budget.
    instruction = (
        "Reconstruct the target module from its contract. It blocks dependent checks. "
        "Trace the public examples by hand, then implement the simplest general algorithm. "
        "Check each boundary and preserve signatures. No special cases keyed to examples."
    )
    packet = {"possible_issues": {"untrusted_public_examples": rows}}
    results = await search.wave([("reason", instruction, packet)], profiles=["medium"])
    if not results or not results[0] or not search.current():
        return None
    row = results[0]
    await search.evaluate_child(row)
    ok = search.current() and row["result"].content in search.passing
    search.record("chain-rescue-result", check=name, passed=ok)
    return row["result"].content if ok else None
