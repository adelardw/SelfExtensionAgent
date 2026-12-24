"""One-step allocation of falsifiable repair hypotheses, local to an edit.

The host scores distinct sites in the *original* replacement region. No worker
text, test identifiers, or diagnostic fragments enter system instructions.
"""

from __future__ import annotations

import ast
import textwrap
from collections import Counter
from dataclasses import dataclass, replace
from itertools import product

# Alternatives are conjectures, not instructions to make particular changes.
PROBES = {
    "guard": "A branch selects the wrong cases. Trace inputs on both sides of its boundary.",
    "iteration": "A loop loses or duplicates an item. Trace zero, one and two iterations.",
    "state": "An update uses stale state or the wrong initial value. Trace two distinct updates.",
    "call": "A call breaks the callee contract. Check argument order and return convention.",
    "index": "An access selects the wrong element. Trace unequal indices or dimensions.",
    "formula": "An operator breaks an invariant. Compare a non-symmetric input against a manual calculation.",
    "output": "The result has the wrong shape, order or identity. Check one degenerate and one ordinary result.",
    "induction": "A recursive case needs a stronger induction hypothesis. Inspect which variable must remain general.",
    "rewrite": "A definition or equality is oriented incorrectly. Trace a single rewrite on each side.",
    "logic": "The proof misses a logical direction or a constructor. Decompose the goal before simplifying.",
}
FAMILIES = (
    (ast.If, "guard"),
    (ast.IfExp, "guard"),
    (ast.Compare, "guard"),
    (ast.For, "iteration"),
    (ast.While, "iteration"),
    (ast.AugAssign, "state"),
    (ast.Assign, "state"),
    (ast.AnnAssign, "state"),
    (ast.Call, "call"),
    (ast.Subscript, "index"),
    (ast.BinOp, "formula"),
    (ast.Return, "output"),
    (ast.Yield, "output"),
)


@dataclass(frozen=True)
class Probe:
    kind: str
    line: int = 0

    def instruction(self):
        where = f" at original body line {self.line}" if self.line else ""
        return f" Test this hypothesis{where}: {PROBES[self.kind]} Reject it if contradicted. Return a complete repair."


def hypotheses(path, original):
    if path.endswith(".lean"):
        return tuple(Probe(k) for k in ("induction", "rewrite", "logic"))
    if not path.endswith(".py") or len(original.encode()) > 5000:
        return ()
    try:
        tree = ast.parse(textwrap.dedent(original))
    except (SyntaxError, ValueError, RecursionError):
        return ()
    # Bound work even with deeply nested or generated input. Prefer distinct
    # source locations, then allow alternative hypotheses about the same line.
    candidates = {}
    for i, node in enumerate(ast.walk(tree)):
        if i >= 500:
            return ()
        if not hasattr(node, "lineno"):
            continue
        for cls, kind in FAMILIES:
            if isinstance(node, cls):
                candidates[Probe(kind, node.lineno)] = None
                break
    return tuple(sorted(candidates, key=lambda p: p.kind in {"state", "output"})[:16])


@dataclass(frozen=True)
class Plan:
    probes: tuple[Probe, ...]
    value: int


class Allocation:
    """A bounded potential game over the roles already admitted for pricing."""

    def __init__(self):
        self.attempts = Counter()
        self.pending = ()
        self.feedback = Counter()

    def propose(self, search, anchor, batches, *, bid=None):
        feedback = search.evidence
        if (
            not feedback
            or not (feedback.region or getattr(search,"stage_preview",False))
            or not batches
            or not feedback.allowed(anchor.actor)
        ):
            return {}
        if anchor.source in feedback.incomplete:
            return {}
        pool = hypotheses(search.path, feedback.region.old if feedback.region else anchor.source)
        if not pool:
            return {}
        # A mask is only an observation. Even several failures may have a
        # single cause. Never partition a test suite by guessed ownership.
        residual = None
        if feedback.ledger and len(search.checks) == 1:
            check = search.checks[0]
            if check in feedback.ledger.unstable:
                return {}
            sample = feedback.ledger.rows.get(anchor.source, {}).get(check)
            if sample and check in feedback.seeded:
                residual = len(sample.failed)
        untried = [p for p in pool if not self.attempts[p]]
        if not untried:
            return {}
        # Maximize the joint objective for the actual one- or two-slot recovery
        # menu. Equal-value plans retain the deterministic AST traversal order.
        plans = {}
        for action, jobs in batches.items():
            if not 1 <= len(jobs) <= 2:
                continue
            feasible = (
                p for p in product(untried, repeat=len(jobs)) if len(set(p)) == len(p)
            )
            plan = max(
                (
                    Plan(
                        p,
                        potential(jobs, p, residual)
                        + sum(self.feedback[x.kind] for x in p)
                        + (
                            sum(
                                round(3 * (bid(job.role, x.kind) - 0.4))
                                for job, x in zip(jobs, p, strict=True)
                            )
                            if bid
                            else 0
                        ),
                    )
                    for p in feasible
                ),
                key=lambda x: x.value,
                default=None,
            )
            if plan:
                plans[action] = plan
        return plans

    def commit(self, plan, record):
        self.pending = plan.probes
        self.attempts.update(self.pending)
        for i, p in enumerate(self.pending):
            record(
                "hypothesis-assigned",
                slot=i,
                family=p.kind,
                line=p.line,
                value=plan.value,
            )

    def settle(self, feedback, anchor, rows, record):
        pending, self.pending = self.pending, ()
        if not pending:
            return
        if len(rows) != len(pending):
            self.attempts.subtract(pending)
            return
        verdicts = feedback.last["outcomes"]
        for probe, status in zip(pending, verdicts, strict=True):
            if status in {"unknown", "unavailable"}:
                self.attempts[probe] -= 1
        if not feedback.allowed(anchor.actor) or anchor.source in feedback.incomplete:
            return
        # Measure a worker's unique coverage only when the entire cohort
        # has comparable masks. Missing data must not inflate marginal credit.
        gains = []
        ledger = feedback.ledger
        checks = feedback.search.checks
        if (
            ledger
            and len(checks) == 1
            and checks[0] in feedback.seeded
            and checks[0] not in ledger.unstable
        ):
            check = checks[0]
            base = ledger.rows.get(anchor.source, {}).get(check)
            if base:
                for row in rows:
                    if (
                        not row
                        or not feedback.allowed(row.actor)
                        or row.source in feedback.incomplete
                    ):
                        break
                    obs = ledger.rows.get(row.source, {}).get(check)
                    if not obs or not base.compatible(obs):
                        break
                    gains.append(
                        base.failed - obs.failed
                        if obs.failed <= base.failed
                        else frozenset()
                    )
        for i, (p, status) in enumerate(zip(pending, verdicts, strict=True)):
            unique = None
            if len(gains) == len(rows):
                unique = len(
                    gains[i].difference(*[g for j, g in enumerate(gains) if i != j])
                )
            # A bounded, revision-local dispatch bias, not evidence that the
            # named hypothesis was true. Unknown observations are censored.
            if unique is not None and status not in {"unknown", "unavailable"}:
                update = (
                    1
                    if unique
                    else -1
                    if status in {"repeat", "regression", "stalled"}
                    else 0
                )
                self.feedback[p.kind] = max(-2, min(2, self.feedback[p.kind] + update))
            record(
                "hypothesis-result",
                slot=i,
                family=p.kind,
                outcome=status,
                unique=unique,
                bias=self.feedback[p.kind],
            )


def potential(jobs, probes, residual):
    """Integer utility units. Second slot earns less if both target one site."""
    sites = {p.line or p.kind for p in probes}
    kinds = {p.kind for p in probes}
    value = 4 * len(sites) + 2 * len(kinds)
    for job, p in zip(jobs, probes, strict=True):
        local = p.kind in {"guard", "index", "call", "rewrite", "state"}
        value += int(local == (job.role == "repair"))
    if len(jobs) > 1:
        value -= 3 if residual and residual > 1 else 7
    return value


def allocate(game, search, anchor, batches, values, *, bid=None, normalized=False):
    plans = game.propose(search, anchor, batches, bid=bid)
    if not plans or any(
        len(j.instruction) > 2300 for batch in batches.values() for j in batch
    ):
        return {}
    # Do not pay for a pair if only one novel assignment remains.
    for action in list(batches):
        if action not in plans:
            del batches[action]
            values.pop(action, None)
            continue
        plan = plans[action]
        batches[action] = [
            replace(j, instruction=j.instruction + p.instruction())
            for j, p in zip(batches[action], plan.probes, strict=True)
        ]
        if normalized:
            # Remove the mechanical reward for width. Price the second
            # participant once, against a prospective observable contrast.
            width = len(plan.probes)
            units = plan.value + (3 if width == 2 else 0)
            values[action] += (units / width - 7) / 20
        else:
            values[action] += (plan.value - 7) / 20
    return plans
