"""Adaptive delegation for checked edits. No model is used to route a request."""

from __future__ import annotations

import json
from dataclasses import dataclass

from .swarm_compose import combine_python
from .swarm_evidence import python_risks
from .swarm_policy import contract, graft


def size(packet):
    return len(json.dumps(packet, ensure_ascii=False).encode())


def pack(payload, role, available):
    """Protect the goal, edit boundaries and function signatures as atomic fields."""
    required = (
        "task",
        "target",
        "replacement_region",
        "target_function",
        "interfaces",
        "numerics",
        "possible_issues",
    )
    if role in {"repair", "review"}:
        required += ("draft",)
    if role == "repair":
        required += ("failure",)
    packet = {key: payload[key] for key in required if key in payload}
    # The optional context allowance shrinks with the unreserved token budget.
    # This is an upper bound on added serialized bytes, not a tokenizer.
    extra = max(0, min(available // 3, 4800 if role == "repair" else 3200))
    limit = size(packet) + extra
    keys = {
        "repair": (
            "api",
            "observed_definitions",
            "reference",
            "excerpts",
            "swarm_graph",
            "untrusted_examples",
        ),
        "review": ("excerpts", "api", "swarm_graph", "reference"),
        "reason": ("reference", "api", "swarm_graph", "excerpts"),
        "implement": ("excerpts", "observed_definitions", "reference"),
    }
    for key in keys[role]:
        value = payload.get(key)
        if value and size({**packet, key: value}) <= limit:
            packet[key] = value
    return packet


@dataclass(frozen=True)
class Offer:
    role: str
    benefit: int
    context: dict
    instruction: str


def score(offer):
    return offer.benefit - size(offer.context) // 512


def marginals(offers, available):
    """Charge overlap only within an obligation. Keep equal scores in prefix order."""
    if available <= 0:
        return
    groups = {}
    pressure = 1 + 8000 // available
    for offer in sorted(offers, key=score, reverse=True):
        group = offer.context.get("target_function", "*")
        i = groups.get(group, 0)
        groups[group] = i + 1
        gain = score(offer) - pressure - 4 * i
        if gain > 0:
            yield offer, gain


def choose(offers, capacity, available):
    """Top positive marginal gains for unit-cost generation slots."""
    if capacity <= 0:
        return []
    ranked = sorted(marginals(offers, available), key=lambda x: x[1], reverse=True)
    return ranked[:capacity]


def options(s, strategies, actor, draft, error, advanced, fresh):
    index = s.progress[actor][0]
    if not s.expected and s.path.endswith(".py"):
        # Independent failing diagnostics may justify several disjoint targets.
        # An SCC with several functions needs a whole-file proposal.
        failures = [(error, index)] + [
            (msg, s.progress[who][0]) for who, _, msg in s.failed[-8:] if who != actor
        ]
        targets = set()
        for message, check in failures:
            specific = contract(draft, message, s.checks[check])
            if specific and specific["target_function"] not in targets:
                targets.add(specific["target_function"])
                yield Offer(
                    "implement",
                    11 if check == index else 6,
                    specific,
                    "Rebuild just the requested function from its interface.",
                )
    if (advanced or fresh) and error:
        yield Offer(
            "repair",
            16 if fresh else 10,
            {"draft": draft, "failure": error},
            strategies["repair"],
        )
    issues = (
        python_risks(s.materialize(draft), s.task) if s.path.endswith(".py") else []
    )
    # Independent work gets no other implementation or raw diagnostic.
    yield Offer(
        "reason",
        9 if not advanced or s.family == "proof" else 4,
        {"possible_issues": issues} if issues else {},
        strategies["reason"],
    )
    yield Offer("implement", 7 if not advanced else 3, {}, strategies["implement"])
    if issues:
        yield Offer(
            "review",
            8,
            {"possible_issues": issues, "draft": draft},
            strategies["review"],
        )


async def search(s, strategies):
    """Return control on saturation. The main actor owns every write and final check."""
    o = s.o
    utility = None
    if s.utility:
        from .swarm_utility import Utility
        utility = Utility()
    dispatched = False
    attempted = set()
    repaired = set()
    best = None

    def fresh_child(who):
        return (
            who != "main"
            and who not in repaired
            and who in o.scheduler.nodes
            and s.capacity(who) > 0
        )

    while s.current():
        available = o.policy.budget.packet()["remaining"] - o.parent_reserve
        parent = "main"
        if s.passing:
            draft = min(s.passing, key=lambda x: len(s.notes.get(x, ())))
            if not s.notes.get(draft) or dispatched:
                s.record("dispatch", action="accept", workers=0, reason="preview")
                return draft
            actor = s.origins[draft]
            offers = [
                Offer(
                    "review",
                    8,
                    {"draft": draft, "possible_issues": s.notes[draft]},
                    strategies["review"],
                )
            ]
            reason = "warning"
        else:
            # Equal verifier progress can hide complementary failures. Each
            # distinct worker may receive one vertical repair, including ties.
            # Prefer a complete new draft over a stale root on a tied score.
            actor, draft, error = max(
                reversed(s.failed), key=lambda r: (s.progress[r[0]], fresh_child(r[0]))
            )
            rank = s.progress[actor]
            advanced = best is None or rank > best
            fresh = fresh_child(actor)
            reason = "progress" if advanced else "untried-child" if fresh else "plateau"
            best = rank
            if s.space:
                from .swarm_space import proposals
                offers = proposals(s, actor, draft, error, advanced, fresh)
            else:
                offers = options(s, strategies, actor, draft, error, advanced, fresh)
            if (advanced or fresh) and actor in o.scheduler.nodes and s.capacity(actor):
                parent = actor
        capacity = min(
            s.capacity(parent),
            o.scheduler.slot_limit,
            int(o.config.get("max_branches", 3)),
        )

        # Count each distinct prompt at most once in this selection.
        def identity(a):
            return a.role, a.instruction, json.dumps(a.context, sort_keys=True)

        if utility:
            offers = utility.prepare(s, offers)
        choices = [a for a in offers if identity(a) not in attempted]
        picked = (
            utility.choose(s, choices, capacity, available)
            if utility else choose(choices, capacity, available)
        )
        wave = [offer for offer, _ in picked]
        if not wave:
            s.record(
                "dispatch",
                action="return",
                workers=0,
                reason="budget" if not capacity else "low-utility" if utility and choices else "saturated",
            )
            return s.passing[0] if s.passing else None
        attempted.update(identity(a) for a in wave)
        if any(a.role == "repair" for a in wave):
            repaired.add(actor)
        dispatched = True
        s.record(
            "dispatch",
            action="delegate",
            workers=len(wave),
            roles=[a.role for a in wave],
            reason=reason,
            parent=parent,
            source_actor=actor,
            capacity=capacity,
            tokens_available=available,
            context_bytes=[size(a.context) for a in wave],
            net=[gain for _, gain in picked],
        )
        jobs = [(a.role, a.instruction, a.context) for a in wave]
        if utility:
            start, before = o.policy.budget.spent, len(s.failed)
        rows = await s.wave(jobs, parent)
        if not s.current():
            return None
        if not rows:
            if utility:
                utility.observe(s, wave[0].role, start, before)
            # Only recover from model truncation or a malformed structured reply.
            # Transport, cancellation and authorization errors terminate the wave.
            if s.passing or not s.recoverable_wave:
                return s.passing[0] if s.passing else None
            continue
        for row in rows:
            # Failed or interrupted siblings may be absent from the returned batch.
            target = row.get("target_function")
            if target:
                merged = graft(draft, row["result"].content, target)
                if merged:
                    await s.evaluate(row["id"], merged)
                else:
                    s.record("incompatible", actor=row["id"], reason="graft")
            else:
                await s.evaluate_child(row)
        if utility:
            utility.observe(s, wave[0].role, start, before)
        if (
            not s.passing
            and s.path.endswith(".py")
            and not s.expected
            and len(s.failed) > 1
        ):
            await combine_python(s, limit=2)
    return None
