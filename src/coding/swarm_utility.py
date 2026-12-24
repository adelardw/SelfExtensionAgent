"""Online, within-edit utility of the next checked branch. No learned parameters."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from .swarm_feedback import size


def signature(message):
    # Temporary directories, line numbers and addresses are not new evidence.
    text = re.sub(r"(?:/private)?/var/folders/\S+|0x[0-9a-f]+|line \d+", "#", message)
    return " ".join(text.split())[-320:]


@dataclass
class Utility:
    """One observation per completed wave; choose again after each observation."""

    attempts: Counter = field(default_factory=Counter)
    gains: Counter = field(default_factory=Counter)
    tokens: Counter = field(default_factory=Counter)
    stalls: int = 0
    measured: bool = False

    def prepare(self, s, offers):
        self.measured = any(
            re.search(r"(?im)^\s*(?:accuracy|score|mae)\s*[:= ]\s*\d", err)
            for _, _, err in s.failed
        )
        return [adapt(a, s.family) if self.measured else a for a in offers]

    def choose(self, s, choices, capacity, available):
        if not capacity or available <= 0 or not choices:
            return []
        # An alternative to branching is to release the slot to the parent.
        # Its opportunity cost grows with stalls and as budget runs out.
        floor = 90 + 55 * self.stalls + 480000 // available
        ranked = []
        repeated = Counter(signature(err) for _, _, err in s.failed if err)
        for option in choices:
            role = option.role
            diagnostic = option.context.get("failure", "")
            repeats = max(0, repeated[signature(diagnostic)] - 1) if diagnostic else 0
            # One pseudo-observation, grounded in the type of available evidence.
            initial = 400
            if diagnostic:
                initial = 730 if re.search(r"Error|error:|failed", diagnostic) else 570
                if not self.measured and not self.stalls and not repeats:
                    # Do not let a large draft alone erase an actionable failure.
                    initial += 230
            elif "target_function" in option.context:
                initial = 540
            elif role == "review":
                initial = 300
            elif role == "reason" and self.stalls:
                initial = 550
            elif role == "implement":
                initial = 330
            if (
                self.measured
                and role == "reason"
                and getattr(s, "family", None) == "prediction"
            ):
                initial = 680
            prompt = (
                size(option.context)
                + len(option.instruction.encode())
                + len(s.task.encode())
            )
            estimated = 1300 + prompt // 3
            # Smoothed progress per 1000 tokens, discounted for repeated diagnostics.
            benefit = initial + self.gains[role]
            cost = estimated + self.tokens[role]
            value = (1000 * benefit) // (cost * (1 + repeats))
            ranked.append((value, option, estimated))
        value, chosen, _ = max(ranked, key=lambda x: x[0])
        dispatch = value > floor
        s.record(
            "utility",
            action=chosen.role if dispatch else "return",
            threshold=floor,
            stalls=self.stalls,
            estimates=[
                {
                    "role": a.role,
                    "per_k": v,
                    "prior_tokens": t,
                    "tried": self.attempts[a.role],
                    "observed_tokens": self.tokens[a.role],
                    "gain": self.gains[a.role],
                }
                for v, a, t in ranked
            ],
        )
        return [(chosen, value - floor)] if dispatch else []

    def observe(self, s, role, start, before):
        # Attribute only direct draft outcomes. Composition is evaluated separately.
        cost = max(0, s.o.policy.budget.spent - start)
        previous = s.failed[:before]
        recent = s.failed[before:]
        old = max((s.progress[a] for a, _, _ in previous), default=())
        new = max((s.progress[a] for a, _, _ in recent), default=())
        known = {signature(msg) for _, _, msg in previous}
        if s.passing and not previous:
            # A lint review starts with a passing incumbent.
            gain = 1000 if len(s.passing) > 1 and not s.notes.get(s.passing[-1]) else 0
        elif s.passing:
            gain = 1000
        elif new > old:
            gain = 600
        elif new == old and any(
            msg and signature(msg) not in known for _, _, msg in recent
        ):
            gain = 100
        else:
            gain = 0
        self.attempts[role] += 1
        self.tokens[role] += max(cost, 1)
        self.gains[role] += gain
        self.stalls = 0 if gain >= 600 else self.stalls + 1
        s.record(
            "utility-result", role=role, gain=gain, tokens=cost, stalls=self.stalls
        )


def rewrites(declarations, goal):
    """Try bounded local simplifications before buying a model call."""
    from .swarm_evidence import _RULE, lean_binders

    names = []
    terms = set(re.findall(r"\b\w+\b", goal.rsplit(":= by", 1)[0]))
    for row in re.split(r"\n(?=\S)", declarations):
        rule = _RULE.match(row)
        if not rule or len(rule[1]) > 120 or rule[1] in names:
            continue
        decl = lean_binders(row[rule.end() :])
        if not decl:
            continue
        left = re.split(r" [=↔] ", decl[1], maxsplit=1)
        if len(left) == 2 and set(re.findall(r"\b\w{2,}\b", left[0])) & terms:
            names.append(rule[1])
            if len(names) >= 4:
                break
    if names:
        # A redundant lemma can make the check fail under warningAsError.
        for n in dict.fromkeys((len(names), 1, min(2, len(names)))):
            rules = ", ".join(names[:n])
            yield f"  simp_all [{rules}] <;> omega\n"


def adapt(offer, family):
    """Select a method change only for independent work after a numeric failure."""
    from dataclasses import replace

    if family == "prediction" and offer.role == "reason":
        return replace(
            offer,
            instruction=(
                "Use a different nonlinear classifier for classification if the contract allows it. "
                "Consider a Gaussian kernel or distance-weighted neighbors. Scale features using training "
                "statistics and handle constant columns. Keep original label codes. "
                "For regression choose a suitable regression method instead."
            ),
        )
    return offer
