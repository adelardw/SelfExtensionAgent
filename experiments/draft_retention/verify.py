"""Recompute finite answers without the harness, model, tools or private records."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import gcd
import re


def rational(text, expected):
    if not isinstance(text, str) or not re.fullmatch(r'-?[0-9]+/[1-9][0-9]*', text):
        return False
    n, d = map(int, text.split('/'))
    return gcd(n, d) == 1 and F(n, d) == expected


def solver(problem):
    """Use different algorithms from those that produced the historical labels."""
    family, data = problem['family'], problem['inputs']
    if family == 'conditional_urn':
        red, blue, draw = data
        counts = [sum(i < red for i in balls)
                  for balls in combinations(range(red + blue), draw) if max(balls) >= red]
        expected = F(sum(counts), len(counts))
        return lambda a: rational(a['value'], expected)
    if family == 'markov_hitting':
        # Birth-death chain. d_i = E_i - E_{i+1}, d_(-1) = 0.
        delta = total = F(0)
        for i, row in enumerate(data[:-1]):
            if any(F(w) for j, w in enumerate(row) if abs(j-i) > 1):
                raise ValueError('Not a birth-death chain')
            delta = (1 + (F(row[i-1]) * delta if i else 0)) / F(row[i+1])
            total += delta
        return lambda a: rational(a['value'], total)
    if family == 'network_reliability':
        # Partition by the vertex set of the component containing 0.
        nodes = frozenset(range(5))

        @lru_cache(None)
        def connected(group):
            other = sorted(group - {0})
            result = F(1)
            for size in range(len(other)):
                for subset in combinations(other, size):
                    part = frozenset(subset) | {0}
                    likelihood = connected(part)
                    for i, j, p in data['edges']:
                        if i in group and j in group and (i in part) != (j in part):
                            likelihood *= 1 - F(p)
                    result -= likelihood
            return result

        reliability = F(1)
        for n in range(4):
            for subset in combinations((1, 2, 3), n):
                part = frozenset(subset) | {0}
                mass = connected(part)
                for i, j, p in data['edges']:
                    if (i in part) != (j in part):
                        mass *= 1 - F(p)
                reliability -= mass
        return lambda a: rational(a['probability'], reliability)
    if family == 'bipartite_cover':
        matched = {}

        def augment(left, seen):
            for u, v in data['edges']:
                if u != left or v in seen:
                    continue
                seen.add(v)
                if v not in matched or augment(matched[v], seen):
                    matched[v] = left
                    return True
            return False

        optimum = sum(augment(v, set()) for v in data['nodes'] if v.startswith('L'))

        def cover(a):
            vertices = a['vertices']
            return (type(a['size']) is int and isinstance(vertices, list)
                    and len(vertices) == len(set(vertices)) == a['size'] == optimum
                    and set(vertices) <= set(data['nodes'])
                    and all(u in vertices or v in vertices for u, v in data['edges']))
        return cover
    if family == 'negative_dag':
        weights = {(u, v): w for u, v, w in data['edges']}
        best = [(0, 1)]
        for target in range(1, 6):
            options = [(best[u][0] + w, best[u][1]) for (u, v), w in weights.items() if v == target]
            score = min(t for t, _ in options)
            best.append((score, sum(n for t, n in options if t == score)))

        def dag(a):
            path = a['path']
            return (type(a['distance']) is int and type(a['count']) is int
                    and (a['distance'], a['count']) == best[5] and isinstance(path, list)
                    and all(type(i) is int for i in path) and path[0] == 0 and path[-1] == 5
                    and sum(weights[edge] for edge in zip(path, path[1:])) == best[5][0])
        return dag
    if family == 'constrained_assignment':
        costs = data['matrix']

        @lru_cache(None)
        def dp(row, mask):
            if row == len(costs):
                return 0, 1
            options = []
            for j, cost in enumerate(costs[row]):
                if cost is not None and not (mask >> j) & 1:
                    tail, count = dp(row+1, mask | (1 << j))
                    options.append((cost + tail, count))
            optimum = min((score for score, _ in options), default=float('inf'))
            return optimum, sum(n for score, n in options if score == optimum)

        def assignment(a):
            jobs = a['assignment']
            return (type(a['cost']) is int and type(a['count']) is int
                    and (a['cost'], a['count']) == dp(0, 0) and isinstance(jobs, list)
                    and len(jobs) == len(set(jobs)) == 4 and all(type(j) is int and 0 <= j < 6 for j in jobs)
                    and sum(costs[r][j] for r, j in enumerate(jobs)) == a['cost'])
        return assignment
    raise ValueError('Unknown task family')


def verify(data):
    if data['schema'] != 1 or not data['runs']:
        raise ValueError('Expected nonempty schema 1')
    checks = list(map(solver, data['problems']))
    for r in data['runs']:
        if type(r['problem']) is not int or not 0 <= r['problem'] < len(checks):
            raise ValueError('Bad task index')
        if r['status'] not in ('paused','error','done') or not r['logged'] and r['events']:
            raise ValueError('Bad run')
        seen = {}
        for e in r['events']:
            if e['id'] not in seen and e['id'] != len(seen) or seen.setdefault(e['id'], e) != e:
                raise ValueError('Inconsistent within-run identity')
            if e['form'] not in ('match','object','other'):
                raise ValueError('Bad form')
            if e['form'] == 'match':
                try:
                    valid = checks[r['problem']](e['answer']) and e['text_present']
                except (TypeError, KeyError, ValueError, IndexError):
                    valid = False
                if valid is not e['hit']:
                    raise ValueError('Independent answer mismatch')
            elif e['hit'] is not False:
                raise ValueError('Historical acceptance without required format')
