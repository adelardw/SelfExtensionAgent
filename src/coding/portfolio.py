"""Bounded candidate portfolio for tasks with a trusted, deterministic verifier.

Only the repair branch receives the rejected root. Other branches are isolated.
No model-owned state, shell access, process launch, network or verifier selection.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

A = TypeVar('A')
FOLLOWUPS = ('repeat1', 'repeat2', 'construct', 'audit', 'repair')


@dataclass(frozen=True)
class Policy:
    small: tuple[str, str]
    large: tuple[str, str]

    def __post_init__(self):
        for route in (self.small, self.large):
            if (not isinstance(route, tuple) or len(route) != 2 or route[0] == route[1]
                    or any(role not in FOLLOWUPS for role in route)):
                raise ValueError('Two distinct, known roles required')

    def plan(self, size: int):
        if type(size) is not int or size < 0:
            raise ValueError('Need a nonnegative task size')
        return ('root', *(self.small if size <= 9 else self.large))


@dataclass(frozen=True)
class Outcome(Generic[A]):
    answer: A | None
    attempts: tuple[tuple[str, str], ...]


def solve(policy: Policy, size: int, propose: Callable[[str, A | None], A | None],
          validate: Callable[[A], str], *, budget: int = 3) -> Outcome[A]:
    """One unit per proposal, including transport failure. Revalidate every proposal.

    Supply a fresh task-scoped callback and immutable values. No attempt is made to
    certify the caller's verifier or to isolate state captured by callbacks.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError('Invalid call budget')
    root = None
    attempts = []
    for role in policy.plan(size)[:budget]:
        candidate = propose(role, root if role == 'repair' else None)
        verdict = 'missing' if candidate is None else validate(candidate)
        if type(verdict) is not str:
            raise TypeError('Expected an explicit verifier verdict')
        attempts.append((role, verdict))
        if verdict == 'pass':
            return Outcome(candidate, tuple(attempts))
        if role == 'root':
            root = candidate
    return Outcome(None, tuple(attempts))
