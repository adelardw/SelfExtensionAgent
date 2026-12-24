"""Inference-only, one-at-a-time variant of the checked Python component search."""

from src.harness.pruned import PrunedSwarm


class SingleSlot(PrunedSwarm):
    """One frozen model, no learned scheduler. Caller bounds each proposal.

    Public checks must run on immutable inputs in an isolated sandbox. Never
    share the instance across tasks. The base class keys observations on the
    exact dependency closure and always requires a final whole-file pass.
    """

    roles = ("implement", "reason", "boundary", "independent")

    def __init__(
        self,
        names,
        verify,
        propose,
        *,
        calls=4,
        checks=24,
        compose_early=False,
        current=lambda: True,
    ):
        if type(calls) is not int or not 1 <= calls <= len(self.roles):
            raise ValueError("Choose one to four proposals")
        if type(checks) is not int or checks < calls:
            raise ValueError("Reserve one joint check per proposal")
        # The parallel parent requires two initial slots. This loop can use one.
        super().__init__(
            names,
            verify,
            propose,
            calls=max(2, calls),
            checks=max(2, checks),
            mode="pool",
            current=current,
        )
        self.left, self.limit = calls, checks
        self.compose_early = compose_early

    async def combine(self):
        # Keep a joint check for each as yet unrequested whole draft.
        if self.limit - self.spent <= self.left or not all(self.pool.values()):
            return None
        original_limit = self.limit
        self.limit -= self.left
        try:
            rows = (
                row
                for row in self.candidates()
                if {k: u.key for k, u in row.items()} not in self.bundles
            )
            answer, _ = await self.observe(rows)
            return answer
        finally:
            self.limit = original_limit

    async def run(self):
        if self.used:
            raise ValueError("Create a new epoch for changed inputs")
        self.used = True
        for role in self.roles[: self.left]:
            if self.invalid or not self.current():
                return None
            row = await self.ask(role, self.names)
            if self.invalid or not self.current():
                return None
            self.add(row)
            if len(row) == len(self.names) and await self.check(None, row):
                return self.winner(row)
            if self.invalid or not self.current():
                return None
            if (self.compose_early or not self.left) and len(self.bundles) > 1:
                answer = await self.combine()
                if answer or self.invalid:
                    return answer
        return None
