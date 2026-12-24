"""Small generated search problems with public feasibility predicates. No execution of model text."""
import itertools
import json
import random

FAMILIES = {'dev': ('subset', 'color'), 'test': ('pack', 'independent', 'exact')}
ROLES = ('root', 'repeat1', 'repeat2', 'construct', 'audit', 'repair')


def generate():
    for split, families in FAMILIES.items():
        for family in families:
            for i in range(12 if split == 'dev' else 24):
                name = f'{family}-{i:02d}'
                rng = random.Random('portfolio-v1/' + name)
                hard = i % 2
                n = 8 + hard * 3
                if family == 'subset':
                    weights = rng.sample(range(3, 45), n)
                    count = 3 + hard
                    spec = dict(weights=weights, count=count, target=sum(rng.sample(weights, count)))
                elif family in ('color', 'independent'):
                    labels = [i % 3 for i in range(n)]
                    rng.shuffle(labels)
                    edges = [[a,b] for a,b in itertools.combinations(range(n), 2)
                             if labels[a] != labels[b] and rng.random() < 0.72]
                    spec = dict(n=n, edges=edges)
                    if family == 'independent':
                        spec['count'] = labels.count(0)
                elif family == 'pack':
                    capacity = 17 + 3 * hard
                    weights = []
                    for _ in range(3 + hard):
                        a, b = sorted(rng.sample(range(2, capacity - 1), 2))
                        weights += [a, b-a, capacity-b]
                    rng.shuffle(weights)
                    spec = dict(weights=weights, bins=3+hard, capacity=capacity)
                else:
                    count = 3 + hard
                    universe = list(range(3 * count))
                    rng.shuffle(universe)
                    sets = [sorted(universe[j:j+3]) for j in range(0,len(universe),3)]
                    while len(sets) < 8 + hard*3:
                        choice = sorted(rng.sample(universe, 3))
                        if choice not in sets:
                            sets.append(choice)
                    rng.shuffle(sets)
                    spec = dict(n=len(universe), sets=sets, count=count)
                yield dict(name=name, family=family, split=split, spec=spec)


def validate(task, answer):
    """The first violation gives a bounded feedback class, never the expected witness."""
    f, s = task['family'], task['spec']
    length = len(s['weights']) if f == 'pack' else s['n'] if f == 'color' else s['count']
    if (type(answer) is not list or len(answer) != length or
            any(type(x) is not int for x in answer)):
        return 'shape'
    bound = {'pack': s.get('bins'), 'color': 3, 'independent': s.get('n'),
             'subset': len(s.get('weights', ())), 'exact': len(s.get('sets', ()))}[f]
    if not all(0 <= x < bound for x in answer):
        return 'range'
    if f in ('subset','independent','exact') and len(set(answer)) != length:
        return 'repeat'
    if f == 'subset':
        ok = sum(s['weights'][i] for i in answer) == s['target']
    elif f == 'color':
        ok = all(answer[i] != answer[j] for i,j in s['edges'])
    elif f == 'independent':
        ok = all(i not in answer or j not in answer for i,j in s['edges'])
    elif f == 'pack':
        loads = [0] * s['bins']
        for i, b in enumerate(answer):
            loads[b] += s['weights'][i]
        ok = max(loads) <= s['capacity']
    elif f == 'exact':
        ok = sorted(x for i in answer for x in s['sets'][i]) == list(range(s['n']))
    else:
        raise ValueError(f)
    return 'pass' if ok else 'constraint'


def compact(value):
    return json.dumps(value, separators=(',', ':'), sort_keys=True, allow_nan=False)


def prompt(task, role, root=None):
    spec = task['spec']
    question = {
        'subset': 'Choose count distinct indices whose weights sum to target.',
        'color': 'Color vertices 0 through n-1 with colors 0,1,2. Adjacent colors must differ. Return one color per vertex in vertex order.',
        'pack': 'Assign all weights to bins numbered 0 through bins-1. Each load must be at most capacity. Return one bin number per item in input order.',
        'independent': 'Choose count distinct vertices in [0,n) with no edge joining two chosen vertices.',
        'exact': 'Choose count distinct indices of sets covering every integer in [0,n) exactly once.'
    }[task['family']]
    if role == 'repair':
        hint = 'Correct this failed attempt. Candidate and first violation: ' + compact(
            [root, validate(task, root)])
    elif role == 'construct':
        hint = 'Start with the most constrained element. Build a feasible witness incrementally, backtracking on conflicts.'
    elif role == 'audit':
        hint = 'Work backwards from all constraints. Test a candidate against each constraint and fix violations before submitting.'
    else:
        hint = 'Find one valid solution.'
    return (question + ' ' + compact(spec) + '\n' + hint +
            '\nUse zero-based indices. Return ONLY a JSON array of integers. No prose or markdown.')
