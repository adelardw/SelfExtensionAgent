"""LoopSwarm observer with dependency-first short circuiting."""

from .loops import LoopSwarm, components


class PrunedSwarm(LoopSwarm):
    """Stop a candidate on its first conclusive failure.

    The verifier must run a mandatory local contract on exactly the supplied
    source and fixed environment. Missing observations never count as passes.
    """

    async def observe(self, rows):
        best = top = None
        skipped = 0
        for row in rows:
            if self.invalid or not self.current():
                return None, None
            edges = {k: set(row[k].deps) if k in row else set() for k in self.names}
            order = [k for group in components(edges) for k in group]
            good = []
            for i, k in enumerate(order):
                ok = await self.check(k, row)
                if ok is None or self.invalid:
                    return None, None
                if ok:
                    good.append(k)
                    continue
                skipped += len(order) - i - 1
                score = (len(good), len(row))
                if top is None or score > top:
                    top = score
                    best = (row, good, [k], False)
                break
            else:
                if await self.check(None, row):
                    self.events.append({"kind": "cut", "skipped": skipped})
                    return self.winner(row), None
                if self.invalid:
                    return None, None
                # A joint failure invalidates this exact combination only.
                if best is None:
                    best = (row, [], list(self.names), True)
            if self.spent >= self.limit - 1:
                break
        self.events.append({"kind": "cut", "skipped": skipped})
        return None, best
