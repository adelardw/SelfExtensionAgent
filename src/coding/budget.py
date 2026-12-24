"""Shared request admission across actors, critics, routers and retrieval.

Reservations use conservative input byte bounds and the actual output cap. They
are not provider tokenization guarantees; unexpected usage is recorded, never
clipped to make a run appear to respect its limit.
"""
import asyncio
import math
from contextlib import contextmanager
from contextvars import ContextVar


class BudgetExceeded(ValueError):
    """Pause before admitting another request beyond the configured envelope."""
    reason = "budget"

    def __init__(self, message, *, reason=None, **details):
        super().__init__(message)
        self.reason = reason or self.reason
        self.bounds = details


_actor = ContextVar('coding_worker', default=None)
active_budget = ContextVar('coding_token_budget', default=None)
_parent_reserve = ContextVar('parent_token_reserve', default=0)
_parent_usd = ContextVar('parent_usd_reserve', default=0.)
_integrating = ContextVar('integrating_actor', default=False)


@contextmanager
def integration_scope():
    """Only direct main turns may spend the protected part of the shared budget."""
    marker = _integrating.set(True)
    try:
        yield
    finally:
        _integrating.reset(marker)


def integration_usd(engine=None):
    b = active_budget.get()
    if b and b.primary is engine and not _integrating.get():
        return max(_parent_usd.get(), b.usd_floor)
    return _parent_usd.get()


@contextmanager
def worker_scope(tokens, actor=None, *, usd=0.):
    # A single floor shared by every descendant, never a new pool per child.
    owner = _actor.set(actor)
    priority = _integrating.set(False)
    marker = _parent_reserve.set(max(_parent_reserve.get(), int(tokens)))
    dollars = _parent_usd.set(max(_parent_usd.get(), float(usd)))
    try:
        yield
    finally:
        _integrating.reset(priority)
        _parent_usd.reset(dollars)
        _parent_reserve.reset(marker)
        _actor.reset(owner)


class TokenBudget:
    def __init__(self, limit):
        self.limit = int(limit)
        if self.limit <= 0:
            raise ValueError('max_total_tokens must be positive')
        self.spent = self.reserved = self.estimated = self.overruns = 0
        self.engines = set()
        self.store = None
        self.hydrated = False
        self.usd = self.pending_usd = 0.
        self.usd_limit = math.inf
        self.released = asyncio.Event()
        self.primary = None
        self.usd_floor = self.token_floor = 0
        self.call_limit = self.call_floor = self.main_calls = self.aux_calls = 0

    def protect(self, primary, *, calls, main, tokens, usd):
        if self.call_limit:
            return  # A nested invocation cannot replenish its parent.
        if type(calls) is not int or type(main) is not int or not 1 <= main <= calls:
            raise ValueError('Require 1 <= integration_calls <= max_model_calls')
        self.primary = primary
        self.call_limit, self.call_floor = calls, main
        self.token_floor, self.usd_floor = tokens, usd

    @property
    def auxiliary_left(self):
        # Reserve a minimum share for main plus a final edit/check/finish window.
        return max(0, self.call_limit - self.aux_calls -
                   max(self.call_floor, self.main_calls + min(3, self.call_floor)))

    def floor(self):
        return max(_parent_reserve.get(), 0 if _integrating.get() else self.token_floor)

    def attach(self, engine):
        if engine not in self.engines:
            self.engines.add(engine)
            # Continuations may hydrate model counters before entering the run.
            if not self.hydrated:
                self.spent += max(0, int(engine.usage().get('tokens', 0)))

    def reserve(self, amount, *, usd=0.):
        if not math.isfinite(usd) or usd < 0:
            raise ValueError('Invalid cost reservation')
        if usd and self.usd + self.pending_usd + usd + integration_usd(self.primary) > self.usd_limit:
            raise BudgetExceeded('Shared cloud spend envelope reached', reason='cost',
                                 request_usd=usd, limit_usd=self.usd_limit, accounted_usd=self.usd,
                                 pending_usd=self.pending_usd, floor_usd=integration_usd(self.primary))
        amount = int(amount)
        if amount < 0:
            raise ValueError('Token reservation cannot be negative')
        # No await between admission and reservation: parallel asyncio callers
        # cannot each spend the same remaining capacity.
        if self.spent + self.reserved + amount + self.floor() > self.limit:
            raise BudgetExceeded(
                f'Shared token budget unavailable: {self.spent} accounted + '
                f'{self.reserved} reserved + {amount} request bound + {self.floor()} parent reserve '
                f'> {self.limit}; checkpoint retained', reason='tokens', request=amount, floor=self.floor())
        if self.call_limit:
            if _integrating.get():
                if self.main_calls + self.aux_calls >= self.call_limit:
                    raise BudgetExceeded('Shared model call limit reached', reason='calls')
                self.main_calls += 1
            else:
                if not self.auxiliary_left:
                    raise BudgetExceeded('Remaining calls reserved for integration', reason='integration_reserve')
                self.aux_calls += 1
        elif self.store:
            if _actor.get() is None:
                self.main_calls += 1
            else:
                self.aux_calls += 1
        self.reserved += amount
        self.pending_usd += usd
        if self.store:
            self.store.save(self)
        return TokenReservation(self, amount, usd)

    def output_capacity(self, prompt_bound, requested):
        """Use remaining capacity without expanding either input or output caps."""
        available = self.limit-self.spent-self.reserved-int(prompt_bound)-self.floor()
        # Do not buy a prompt that leaves only a handful of output tokens. Small
        # explicitly bounded calls retain their original smaller allowance.
        minimum = min(int(requested), 512)
        if available < minimum:
            raise BudgetExceeded(
                f'Shared token budget unavailable: {self.spent} accounted + {self.reserved} reserved; '
                f'{prompt_bound} input bound leaves {max(0, available)} output tokens '
                f'(minimum {minimum}) within {self.limit}; checkpoint retained',
                reason='tokens', input=prompt_bound, minimum_output=minimum, floor=self.floor())
        return min(int(requested), available)

    async def wait_for_peer(self):
        """Wait only before a worker POST. The existing holders never wait on us."""
        if _actor.get() is None or not self.reserved:
            return False
        await self.released.wait()
        return True

    def packet(self):
        calls = dict(call_limit=self.call_limit, main_floor=self.call_floor, main_calls=self.main_calls,
                     auxiliary_calls=self.aux_calls, auxiliary_left=self.auxiliary_left) if self.call_limit else {}
        if self.store:
            calls.update(scope=self.store.scope, main_calls=self.main_calls, auxiliary_calls=self.aux_calls,
                         spent_usd=self.usd, pending_usd=self.pending_usd)
        return {**calls, 'limit': self.limit, 'accounted': self.spent, 'reserved': self.reserved,
                'estimated': self.estimated, 'remaining': max(0, self.limit-self.spent-self.reserved),
                'provider_bound_overruns': self.overruns}


class TokenReservation:
    def __init__(self, budget, amount, usd=0.):
        self.usd, self.billed = usd, None
        self.budget, self.amount = budget, amount
        self.sent = False
        self.actual = None
        self.closed = False

    def __enter__(self):
        return self

    def usage(self, value, input_key='prompt_tokens', output_key='completion_tokens'):
        cost = value.get('cost')
        if self.usd and type(cost) in (float, int) and math.isfinite(cost) and cost >= 0:
            self.billed = cost
        counts = [value.get(input_key), value.get(output_key)]
        if all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in counts):
            self.actual = sum(counts)

    def rejected(self):
        self.actual = self.billed = 0

    def __exit__(self, *_):
        if self.closed:
            return
        self.closed = True
        charged = self.actual if self.actual is not None else self.amount if self.sent else 0
        self.budget.reserved -= self.amount
        self.budget.pending_usd = max(0., self.budget.pending_usd - self.usd)
        if self.sent:
            self.budget.usd += self.usd if self.billed is None else self.billed
        self.budget.released.set()
        self.budget.released.clear()
        self.budget.spent += charged
        actor = _actor.get()
        if actor is not None:
            actor.tokens += charged
        if self.sent and self.actual is None:
            self.budget.estimated += charged
        if charged > self.amount:
            self.budget.overruns += 1
        if self.budget.store:
            self.budget.store.save(self.budget)


def budget_for(engine):
    budget = active_budget.get()
    if budget is None:
        budget = getattr(engine, '_token_budget', None)
        if budget is None:
            budget = engine._token_budget = TokenBudget(engine.config.get('max_total_tokens', 120000))
    budget.attach(engine)
    return budget


@contextmanager
def token_scope(limit):
    # A nested run cannot reset its parent's allowance.
    budget = active_budget.get() or TokenBudget(limit)
    token = active_budget.set(budget)
    try:
        yield budget
    finally:
        active_budget.reset(token)
