"""Metered search for callers with immutable candidates and a trusted checker."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

A = TypeVar('A')


@dataclass(frozen=True)
class SearchResult(Generic[A]):
    answer: A | None
    counts: tuple[int, ...]
    winner: int | None


def interleave(streams, verify: Callable[[A], bool], *, budget: int) -> SearchResult[A]:
    """One unit per yield, strict round robin, dropping exhausted streams.

    A stream emits None for a partial or pruned state. Every state consumes a
    unit. The caller must bound the work and side effects within an iterator.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError('Invalid probe budget')
    from collections import deque
    queue = deque((i, iter(stream)) for i, stream in enumerate(streams))
    counts = [0] * len(queue)
    while budget and queue:
        i, it = queue.popleft()
        try:
            candidate = next(it)
        except StopIteration:
            continue
        counts[i] += 1
        budget -= 1
        if candidate is not None and verify(candidate) is True:
            return SearchResult(candidate, tuple(counts), i)
        queue.append((i,it))
    return SearchResult(None, tuple(counts), None)


def packing_prefixes(weights, bins, capacity, *, descending, symmetry, counters):
    """Emit one state per attempted nonempty prefix, with identical bins.

    The output bin labels follow original item order. The counters object is
    per stream. It also accounts for the labels visited but eliminated.
    """
    if (type(bins) is not int or bins <= 0 or type(capacity) is not int or capacity <= 0
            or not weights or any(type(w) is not int or w <= 0 for w in weights)):
        raise ValueError('Positive integral weights, bin count and capacity required')
    remaining = [capacity] * bins
    order = list(range(len(weights)))
    if descending:
        order.sort(key=lambda i: -weights[i])
    answer = [-1] * len(order)
    counters.update(scanned=0, skipped=0)

    def visit(depth):
        index = order[depth]
        weight = weights[index]
        seen = set()
        for b, space in enumerate(remaining):
            counters['scanned'] += 1
            if symmetry and space in seen:
                counters['skipped'] += 1
                continue
            seen.add(space)
            if space < weight:
                yield None
                continue
            answer[index] = b
            remaining[b] -= weight
            if depth+1 == len(order):
                yield answer.copy()
            else:
                yield None
                yield from visit(depth+1)
            remaining[b] += weight
    yield from visit(0)
