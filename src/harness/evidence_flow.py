"""Public contract planning and revision-local selection of complementary evidence."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .probes import Law

if TYPE_CHECKING:
    from .recursive import Candidate


def owner_targets(task, targets):
    """Only disambiguate a single explicit output and explicitly labelled references."""
    if len(targets) < 2:
        return targets
    # Ignore a reference only when an exclusive creation directive is present.
    outputs = re.findall(r"(?im)(?:^|[.!?]\s+)create +([\w/-]+\.py)(?=[ .\n]|$)", task)
    refs = re.findall(
        r"(?im)(?:^|[.!?]\s+)(?:read-only +)?reference(?: source)? *: *([\w/-]+\.py)\.?(?=\s|$)",
        task,
    )
    if (
        len(outputs) == 1
        and outputs[0] in targets
        and outputs[0] not in refs
        and set(targets) == set(outputs + refs)
        and re.search(
            r"(?im)(?:^|[.!?]\s+)only (?:the |this )?new (?:module|file) may (?:be (?:written|changed)|change)\.(?:\s|$)",
            task,
        )
    ):
        return outputs
    return targets


_ERRORS = ("ValueError", "TypeError", "IndexError", "KeyError", "ZeroDivisionError")


def exception_laws(task):
    """Parse binding negative examples, never execute a user expression."""
    from .verification import HEADER, literal

    if len(task.encode()) > 6000:
        return ()
    headers = HEADER.findall(task)
    names = {name: params for name, params, _ in headers}
    if not names or len(names) != len(headers):
        return ()
    cases, conflicts = {}, set()
    for line in task.splitlines():
        # A complete assertion is required. Only inert positional arguments.
        if len(line) > 320:
            continue
        match = re.fullmatch(
            r"([a-zA-Z]\w{0,55}\(.*\)) (?:must raise|raises) (\w+)\.?", line.strip()
        )
        if not match or match[2] not in _ERRORS:
            continue
        try:
            call = ast.parse(match[1], mode="eval").body
            if (
                not isinstance(call, ast.Call)
                or not isinstance(call.func, ast.Name)
                or call.func.id not in names
                or call.keywords
                or not 1 <= len(call.args) <= 6
            ):
                continue
            args = [literal(x) for x in call.args]
            encoded = json.dumps(args, ensure_ascii=False, allow_nan=False)
            if len(encoded.encode()) > 600:
                continue
        except (ValueError, SyntaxError, TypeError, RecursionError, ArithmeticError):
            continue
        key = call.func.id, encoded
        if key in cases and cases[key][0] != match[2]:
            conflicts.add(key)
        cases[key] = (match[2], args)
    laws = [
        Law("invariant_raises", (key[0],), (case,))
        for key, case in cases.items()
        if key not in conflicts
    ]
    # A cycle is a finite witness to a universally stated rejection rule.
    # Require explicit directed graph type, unary signature and unconditional clause.
    for name, signature, desc in headers:
        if not signature.isidentifier() or not re.search(
            r"\b(?:networkx|nx)\.DiGraph\b", desc
        ):
            continue
        rules = re.findall(
            r"(?:^|\.\s+)(?:Reject cycles by raising (\w+)|Raise (\w+) on cycles)\.(?=\s|$)",
            desc,
        )
        if len(rules) == 1 and (error := "".join(rules[0])) in _ERRORS:
            laws.append(Law("invariant_cycle", (name,), ((error, [[0, 1], [1, 0]]),)))
    return tuple(laws[:6])


@dataclass(frozen=True)
class Offer:
    anchor: Candidate
    donor: Candidate
    card: dict
    value: float


def public_mask(controller, candidate):
    """A fixed panel is essential. Unmeasured, stale and private rows cannot bid."""
    evidence = controller.feedback
    if not evidence or not controller.shareable(candidate.actor):
        return None
    checks = evidence.search.checks
    if (
        not checks
        or len(checks) != len(set(checks))
        or candidate.source in evidence.incomplete
    ):
        return None
    if evidence.ledger and evidence.ledger.unstable.intersection(checks):
        return None
    row = evidence.search.contract_checks.get(candidate.source)
    if not row or row[0] & row[1] or row[0] | row[1] != set(checks):
        return None
    return frozenset(i for i, label in enumerate(checks) if label in row[1])


def offer(controller, anchor, parent):
    """Price a specific receiver and donor before spending a generation slot."""
    needed = public_mask(controller, anchor)
    if not needed or not controller.lattice.ceiling & 1:
        return None
    best = None
    for donor in controller.history[-64:]:
        if (
            donor.actor not in controller.roles
            or donor.actor == anchor.actor
            or controller._ancestor(donor.actor, parent)
            or donor.actor == parent
            or (
                anchor.actor != "main"
                and (
                    controller._ancestor(anchor.actor, donor.actor)
                    or controller._ancestor(donor.actor, anchor.actor)
                )
            )
        ):
            continue
        other = public_mask(controller, donor)
        if not other or not needed - other:
            continue
        fixed = sorted(needed - other)[:8]
        keep = sorted(other - needed)[:8]
        card = {"actor": donor.actor, "peer_passes": fixed, "preserve": keep}
        # Penalize regression risk, serialized cost and repeating an unchanged transfer.
        if (parent, needed, other) in controller.delivered:
            continue
        size = len(json.dumps(card).encode())
        price = size / (1024 if controller.left == 1 else 2048)
        gain = len(fixed) / (len(needed) + len(other - needed))
        value = gain - price
        if value > 0 and (best is None or value > best.value):
            best = Offer(anchor, donor, card, value)
    return best


def select_parent(controller, candidates):
    """Keep the strongest partial solution unless another branch enables a better union."""
    if not candidates or not controller.lattice.ceiling & 1:
        return None
    options = []
    for anchor in candidates[-32:]:
        bid = offer(controller, anchor, anchor.actor)
        if bid:
            needed = public_mask(controller, anchor)
            remaining = len(needed) - len(bid.card["peer_passes"])
            options.append((remaining, -bid.value, bid))
    if not options:
        return None
    remaining, _, best = min(options, key=lambda x: x[:2])
    for c in controller.history:
        row = public_mask(controller, c)
        if row is not None and len(row) <= remaining:
            return None
    return best
