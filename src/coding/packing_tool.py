"""Bounded data-only math tool for identical-capacity bin feasibility."""
import json

from .probe_search import interleave, packing_prefixes


def _unique(items):
    if len(dict(items)) != len(items):
        raise ValueError('Duplicate packing field')
    return dict(items)


def solve_packing(args):
    if set(args) != {'op','expr'} or args['op'] != 'pack':
        raise ValueError('Supply only op=pack and a JSON string in expr')
    expr = args['expr']
    if not isinstance(expr,str) or len(expr)>2048:
        raise ValueError('Expected a JSON string of up to 2048 characters')
    try:
        spec = json.loads(expr,object_pairs_hook=_unique)
    except RecursionError as exc:
        raise ValueError('Packing input too deep') from exc
    if (type(spec) is not dict or set(spec) - {'weights','capacity','bins','budget'}
            or not {'weights','capacity','bins'} <= spec.keys()):
        raise ValueError('Expected weights, capacity, bins and optional budget')
    weights, cap, bins = spec['weights'], spec['capacity'], spec['bins']
    budget = spec.get('budget',128)
    if (type(weights) is not list or not 1<=len(weights)<=64 or
            not all(type(w) is int and 1<=w<=10**9 for w in weights)
            or type(bins) is not int or not 1<=bins<=16
            or type(cap) is not int or not 1<=cap<=10**9
            or type(budget) is not int or not 1<=budget<=4096):
        raise ValueError('Expected 1..64 weights, 1..16 bins, positive integers up to 10^9, budget 1..4096')

    def check(answer):
        if len(answer)!=len(weights) or any(type(i) is not int or not 0<=i<bins for i in answer):
            return False
        return all(sum(w for w,i in zip(weights,answer) if i==b)<=cap for b in range(bins))

    counters = {}
    stream = packing_prefixes(weights,bins,cap,descending=True,symmetry=True,counters=counters)
    result = interleave([stream],check,budget=budget)
    return dict(ok=True, operation='pack', resolved=result.answer is not None,
                result=dict(assignment=result.answer, probes=result.counts[0], **counters),
                limitation='Checked feasible assignment in input order, zero-based bins. '
                           'A missing witness leaves feasibility unknown. No optimality claim.')
