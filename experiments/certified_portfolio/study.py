"""Paired replay and policy selection. No network. Use --freeze before collecting test."""
import argparse
import collections
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
from fractions import Fraction
import statistics
import sys

HERE = Path(__file__).resolve().parent
if (HERE/'portfolio.py').is_file():
    from portfolio import FOLLOWUPS, Policy, solve
else:
    sys.path.insert(0, str(HERE.parents[1]))
    from src.coding.portfolio import FOLLOWUPS, Policy, solve
from tasks import generate, validate, compact, ROLES

REPEAT = ('repeat1','repeat2')
FIXED = ('construct','audit')
REPAIR = ('repair','construct')
ROUTES = tuple(itertools.permutations(FOLLOWUPS, 2))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_manifest(name):
    for line in (HERE/name).read_text().splitlines():
        sha, file = line.split('  ')
        if digest(HERE/file) != sha:
            raise ValueError(f'Input changed: {file}')


def size(task):
    s = task['spec']
    return s.get('n') if 'edges' in s else len(s.get('weights',s.get('sets',[])))


def read(split):
    tasks = {t['name']:t for t in generate() if t['split'] == split}
    data = {key:{} for key in tasks}
    for line in (HERE/f'{split}.jsonl').read_text().splitlines():
        row = json.loads(line)
        name, role = row['name'], row['role']
        if name not in tasks or role not in ROLES or role in data[name]:
            raise ValueError('Unexpected task, role or duplicate')
        if row['status'] != 'ok':
            if row['answer'] is not None:
                raise ValueError('Unavailable response cannot carry a candidate')
        else:
            if (not all(type(row[k]) is int and row[k]>=0 for k in ('prompt','output','cached','ms'))
                    or row['cached'] > row['prompt'] or row['output'] > 96
                    or not 0 <= row['cost'] < 0.00012):
                raise ValueError('Usage outside protocol')
        data[name][role] = row
    for name, rows in data.items():
        required = set(ROLES)
        if validate(tasks[name], rows['root']['answer']) == 'pass':
            required.remove('repair')
        if set(rows) != required:
            raise ValueError('Incomplete acquisition')
    return [(task,data[name]) for name,task in tasks.items()]


def execute(case, routes, budget=3):
    task, rows = case
    def callback(role, root):
        if role == 'repair' and root != rows['root']['answer']:
            raise ValueError('Invalid counterfactual repair context')
        return rows[role]['answer']
    result = solve(Policy(*routes), size(task), callback, lambda a: validate(task,a), budget=budget)
    used = [rows[role] for role, _ in result.attempts]
    return dict(name=task['name'], family=task['family'], roles=[r['role'] for r in used],
                solved=int(result.answer is not None), calls=len(used),
                tokens=sum(r.get('prompt',0)+r.get('output',0) for r in used),
                cached=sum(r.get('cached',0) for r in used), usd=sum(r.get('cost',0) for r in used),
                missing=sum(r['status']!='ok' for r in used))


def credit(data):
    """Exact Shapley allocation of additional witnessed coverage after a failed root."""
    shares = {r:Fraction(0) for r in FOLLOWUPS}
    covered = 0
    for task, rows in data:
        if validate(task,rows['root']['answer']) == 'pass':
            continue
        winners = [r for r in FOLLOWUPS if validate(task,rows[r]['answer']) == 'pass']
        if winners:
            covered += 1
            for r in winners:
                shares[r] += Fraction(1,len(winners))
    if sum(shares.values()) != covered:
        raise ValueError('Credit mismatch')
    return shares


def select(dev):
    def score(plan):
        rows = [execute(c, plan) for c in dev]
        return (-sum(r['solved'] for r in rows), sum(r['tokens'] for r in rows),
                sum(r['calls'] for r in rows), plan)
    shares = [credit([c for c in dev if (size(c[0]) > 9) == big]) for big in (False,True)]
    seeded = tuple(tuple(sorted(s, key=lambda x: (-s[x], x))[:2]) for s in shares)
    seen = {(r,r) for r in (REPEAT,FIXED,REPAIR)} | {seeded}
    history = []
    for generation in range(5):
        elite = sorted(seen,key=score)[:4]
        history.append(dict(generation=generation, evaluated=len(seen), best=score(elite[0])))
        if generation == 4:
            break
        for a,b in itertools.product(elite,repeat=2):
            seen.add((a[0],b[1]))
        for a in elite:
            for j in range(2):
                for candidate in ROUTES:
                    if sum(x!=y for x,y in zip(candidate,a[j])) == 1:
                        seen.add((candidate,a[1]) if j==0 else (a[0],candidate))
    best = min(seen, key=score)
    exhaustive = min(itertools.product(ROUTES, repeat=2),key=score)
    fixed = min(((r,r) for r in ROUTES),key=score)
    return dict(selected=best, best_fixed=fixed, exhaustive=exhaustive,
                fitness=score(best), optimum=score(exhaustive), history=history,
                credit=[{k:str(v) for k,v in s.items()} for s in shares], seed=seeded)


def paired(a,b):
    if not a or [r['name'] for r in a] != [r['name'] for r in b]:
        raise ValueError('Pair mismatch')
    strata = collections.defaultdict(list)
    for x,y in zip(a,b):
        strata[x['family']].append(x['solved']-y['solved'])
    diffs = sum(strata.values(),[])
    w,l = diffs.count(1),diffs.count(-1)
    n = w+l
    p = min(1., 2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n)
    rng = random.Random(261213)
    samples = sorted(sum(sum(rng.choices(v,k=len(v))) for v in strata.values())/len(a)
                     for _ in range(10000))
    return dict(wins=w, losses=l, ties=len(a)-n, p=p, difference=sum(diffs)/len(a),
                range95=[samples[249],samples[9749]])


def summarize(rows):
    return dict(tasks=len(rows), **{k:sum(r[k] for r in rows)
                for k in ('solved','calls','tokens','cached','usd','missing')},
                median_tokens=statistics.median(r['tokens'] for r in rows),
                mean_tokens=statistics.mean(r['tokens'] for r in rows),
                families={f:sum(r['solved'] for r in rows if r['family']==f)
                          for f in sorted({r['family'] for r in rows})})


def evaluate(data, choice):
    plans = {n:(p,p) for n,p in [('root',REPEAT),('repeat',REPEAT),('fixed',FIXED),('repair',REPAIR)]}
    plans.update({n:choice[n] for n in ('selected','best_fixed')})
    pairs = {k:[execute(c,p,1 if k=='root' else 3) for c in data] for k,p in plans.items()}
    return dict(primary=paired(pairs['selected'],pairs['repeat']),
                totals={k:summarize(v) for k,v in pairs.items()},
                allocation={k:str(v) for k,v in credit(data).items()}, outcomes=pairs)


def render(result):
    return json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for arg in ('freeze','score','check'):
        modes.add_argument('--'+arg,action='store_true')
    args = parser.parse_args()
    check_manifest('plan.sha256')
    choice = select(read('dev'))
    if args.freeze:
        if (HERE/'test.jsonl').exists():
            raise ValueError('Test already present')
        with (HERE/'choice.json').open('x') as out:
            out.write(render(choice))
        print(render(choice))
        return
    if render(choice) != (HERE/'choice.json').read_text():
        raise ValueError('Selection drift')
    result = evaluate(read('test'),choice)
    if args.score:
        with (HERE/'results.json').open('x') as out:
            out.write(render(result))
    elif render(result) != (HERE/'results.json').read_text():
        raise ValueError('Scoring drift')
    print(render({k:v for k,v in result.items() if k!='outcomes'}))


if __name__ == '__main__':
    main()
