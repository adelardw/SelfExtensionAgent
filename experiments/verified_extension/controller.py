"""Generic finite portfolio expansion with strict accounting and a holdout gate."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Outcome:
    accepted: bool
    spent: int

    def checked(self, cap: int):
        if (
            type(self.accepted) is not bool
            or type(self.spent) is not int
            or not 1 <= self.spent <= cap
        ):
            raise ValueError("Invalid checker result or charge")
        return self


@dataclass(frozen=True)
class Selection[A]:
    action: A
    bill: int
    status: str
    ranking: tuple[tuple[int, int], ...] = ()
    nominee: int | None = None
    validation: tuple[tuple[int, int], ...] = ()


def select[T, A](
    tasks: Sequence[T],
    incumbent: A,
    proposals: Sequence[A],
    run: Callable[[T, A, int], Outcome],
    *,
    cap: int,
    budget: int,
) -> Selection[A]:
    """Only the fitting half influences ranking. Validation can veto, never re-rank."""
    if not tasks or len(tasks) % 2 or not proposals or cap < 1 or budget < 0:
        raise ValueError(
            "Expected paired development batch, proposals and positive cap"
        )
    half = len(tasks) // 2
    overhead = len(proposals) + 2
    reserve = overhead + half * (len(proposals) + 2) * cap
    if budget < reserve:
        return Selection(incumbent, 0, "skipped")

    def grade(rows, action):
        hits = cost = 0
        for row in rows:
            outcome = run(row, action, cap).checked(cap)
            cost += outcome.spent
            hits += outcome.accepted
        return hits, cost

    scores = tuple(grade(tasks[:half], a) for a in proposals)
    nominee = max(range(len(scores)), key=lambda i: (scores[i][0], -scores[i][1]))
    winner = proposals[nominee]
    checks = tuple(grade(tasks[half:], a) for a in (incumbent, winner))
    bill = overhead + sum(cost for _, cost in scores + checks)
    promote = checks[1][0] > checks[0][0]
    return Selection(
        winner if promote else incumbent,
        bill,
        "promoted" if promote else "rejected",
        scores,
        nominee,
        checks,
    )


def deploy[T, A](
    tasks: Sequence[T],
    action: A,
    run: Callable[[T, A, int], Outcome],
    *,
    budget: int,
    bill: int = 0,
    carry: bool = False,
    limit: int = 256,
):
    """Fixed shares or causal rollover. Unused capacity cannot move backwards."""
    if not tasks or not 0 <= bill <= budget or limit < 1:
        raise ValueError("Invalid batch or budget")
    share, extra = divmod(budget - bill, len(tasks))
    saved = 0
    for i, task in enumerate(tasks):
        grant = share + int(i < extra) + (saved if carry else 0)
        cap = min(limit, grant)
        out = run(task, action, cap).checked(cap) if cap else Outcome(False, 0)
        saved = grant - out.spent
        yield cap, out


@dataclass
class BreakEven:
    """One epoch. Before a request, compare known avoidable rent to build price."""

    price: int
    rent: int = 0

    def should_build(self, saving: int) -> bool:
        if self.price <= 0 or self.rent < 0 or saving < 0:
            raise ValueError("Invalid marginal charges")
        if self.rent + saving >= self.price:
            return True
        self.rent += saving
        return False
