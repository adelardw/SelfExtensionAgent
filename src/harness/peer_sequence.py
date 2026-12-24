"""Evaluate the first sibling before allocating the second single-slot request."""

from copy import deepcopy
from dataclasses import replace

from src.security.sensitive import SecurityViolation, guard_text

from .collective_policy import residual
from .peer_examples import public_delta


def domain_route(controller, search):
    """A public, repeatable reference can replace a per-case failure ledger."""
    lab = getattr(search, "experiments", None)
    if not lab or len(search.checks) != 1 or search.expected:
        return False
    domain = lab.domains.get(search.checks[0])
    collective = getattr(getattr(search, "joint", None), "collective", None)
    return bool(
        domain
        and domain.share_witness is True
        and domain.path == search.path
        and controller.exchange == "auto"
        and controller.lattice
        and controller.lattice.ceiling & 1
        and collective
        and collective.addressed
        and collective.control
        and search.o.harness.config.get("swarm_sequential_peer", True) is True
        and search.o.harness.config.get("swarm_reference_peer", "answer")
        in ("input", "answer")
    )


async def verified_card(controller, search, donor):
    """One-use counterexample. No private code, observations or test identifiers."""
    if not donor or donor.passed or not domain_route(controller, search):
        return None
    from .discovery import digest, encode, expected_digest

    lab = search.experiments
    name = search.checks[0]
    owner = search.o
    node = owner.scheduler.nodes.get(donor.actor)

    def valid():
        return (
            node
            and not node.generation
            and controller.shareable(donor.actor)
            and not owner.control.version(donor.actor)
            and not owner.control.pending
            and not owner.control.version()
            and not owner.scheduler.harnesses.enabled
            and search.current()
            and "read" in owner.scheduler.nodes["main"].tools
        )

    if not valid():
        return None
    key = name, donor.actor
    # A red public suite normally short-circuits the extra panel. Spend at
    # most two sandbox calls, leaving two for checking the next candidate.
    if key not in lab.offers and key not in lab.probed and search.rep_left >= 4:
        await lab.probe(search, name, donor.source, donor.actor, include_seeds=True)
    offer = lab.offers.pop(key, None)
    if not offer or not valid():
        return None
    domain, revision, source, args, expected = offer
    if (
        owner.ws.revision != revision
        or lab.domains[name] is not domain
        or digest(donor.source) != source
    ):
        return None
    try:
        answer = domain.reference(*deepcopy(args))
        if expected_digest(domain, answer) != expected:
            return None
        card = {"actor": donor.actor, "function": domain.function, "args": args}
        if owner.harness.config.get("swarm_reference_peer", "answer") == "answer":
            card["reference_result"] = answer
            if domain.observe is None:
                # JSON alone cannot preserve a tuple or a non-string key.
                card["python_result"] = repr(answer)
        text = encode(card)
        if len(text) > 512:
            return None
        guard_text(text)
        return card
    except SecurityViolation:
        raise
    except (
        ValueError,
        TypeError,
        ArithmeticError,
        LookupError,
        RecursionError,
        OSError,
    ):
        return None


def eligible(controller, search, jobs):
    if len(jobs) != 2 or not (
        controller._addressed() or domain_route(controller, search)
    ):
        return False
    scheduler = search.o.scheduler
    return (
        search.o.harness.config.get("swarm_chain", True) is True
        and getattr(scheduler, "slot_limit", 0) == 1
        and not getattr(getattr(scheduler, "harnesses", None), "enabled", False)
        and not search.o.control.version()
        and not search.o.control.pending
        and search.joint.collective.control
    )


def witness(controller, donor):
    """Distinguish solved, broken and remaining public cases without copying a draft."""
    feedback = controller.feedback
    if not donor or not controller.shareable(donor.actor):
        return None
    remaining = residual(feedback, donor)
    if not remaining:
        return None
    search = feedback.search
    name = search.checks[0]
    original = feedback.ledger.baseline[name].failed
    fixed = original - remaining
    broken = remaining - original
    # Prefer a concrete outstanding challenge. The example is evidence of a
    # requirement, never of the correctness of the sibling's implementation.
    example = public_delta(search, name, remaining, fixed)
    if not example and not fixed and not broken:
        return None
    return dict(
        actor=donor.actor,
        remaining=len(remaining),
        fixed=len(fixed),
        regressions=len(broken),
        **example,
    )


async def sequential(controller, search, jobs, run):
    first = await run(jobs[0])
    if not search.current():
        return None
    if first and first.passed and controller.shareable(first.actor):
        search.record("peer-saved", actor=first.actor)
        return [first, None]
    job = jobs[1]
    issues = job.context.get("possible_issues", {})
    trial = None
    channel = search.joint.collective.context
    card = None
    kind = None
    if (
        controller.lattice.ceiling & 1
        and "peer_evidence" not in issues
        and not search.o.control.pending
        and not search.o.control.version()
        and search.o.harness.config.get("swarm_sequential_peer", True) is True
    ):
        card = await verified_card(controller, search, first)
        if not search.current():
            return None
        if not card and (
            not getattr(search, "experiments", None) or controller._addressed()
        ):
            card = witness(controller, first)
    start = len(search.trace)
    if card:
        kind = "reference-peer" if "args" in card else "peer_evidence"
        trial, send = channel.assign(kind)
        if send:
            job = replace(
                job,
                context={
                    **job.context,
                    "possible_issues": {**issues, "peer_evidence": card},
                },
            )
            # This packet was assigned after pricing. Do not reward the old lattice.
            controller.decision = None
    search.record("peer-window", offered=bool(card), channel=kind)
    try:
        second = await run(job)
    except BaseException:
        if trial is not None:
            channel.pending.pop(trial, None)
        raise
    if trial is not None:
        if (
            not search.current()
            or not controller.shareable(first.actor)
            or (second and not controller.shareable(second.actor))
        ):
            channel.pending.pop(trial, None)
            return None
        delivered = any(
            second is not None
            and e.get("actor") == second.actor
            and e["kind"] == "exchange-input"
            and e["edge"] == "peer_evidence"
            and e["source"] == first.actor
            for e in search.trace[start:]
        )
        channel.close(trial, delivered, bool(second and second.passed))
    return [first, second]
