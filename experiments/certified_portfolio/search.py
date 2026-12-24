"""Secondary study. Explicitly charge every prefix visited, including violations."""
import argparse
import json
import random
import statistics

from study import HERE, check_manifest, read, render
from tasks import validate
if (HERE/'probe_search.py').is_file():
    from probe_search import interleave
else:
    from src.coding.probe_search import interleave

LIMITS = (16,32,64,128)
MODES = ('blind','random','guided','alternate')


def prefixes(task, order, hint):
    s, f = task['spec'], task['family']
    packing = f == 'pack'
    limit = s['bins'] if packing else (s['n'] if f == 'independent' else len(s['sets']))
    length = len(s['weights']) if packing else s['count']
    domain = list(range(limit))
    if order == 'random':
        random.Random('order-v1/' + task['name']).shuffle(domain)
    if order == 'guided' and not packing:
        domain = list(dict.fromkeys([x for x in hint or [] if x in domain] + domain))

    def visit(path):
        choices = domain
        if packing and order == 'guided' and hint and len(path) < len(hint):
            choices = sorted(domain, key=lambda x:x != hint[len(path)])
        for x in choices:
            if not packing and path and x <= path[-1]:
                continue
            p = path + [x]
            if packing:
                ok = sum(s['weights'][i] for i,v in enumerate(p) if v==x) <= s['capacity']
            else:
                ok = limit-1-x >= length-len(p)
                if f == 'independent':
                    ok &= all(i not in p or j not in p for i,j in s['edges'])
                elif f == 'exact':
                    ok &= all(set(s['sets'][x]).isdisjoint(s['sets'][j]) for j in path)
                else:
                    raise ValueError(f)
            yield p if ok and len(p)==length else None
            if ok and len(p)<length:
                yield from visit(p)
    yield from visit([])


def one(case, mode, budget):
    task,rows = case
    root = rows['root']
    branches = ('blind','guided') if mode=='alternate' else (mode,)
    paid = 'guided' in branches
    streams = [prefixes(task,b,root['answer'] if b=='guided' else None) for b in branches]
    ans = interleave(streams,lambda a:validate(task,a)=='pass',budget=budget)
    return dict(name=task['name'],family=task['family'],witness=ans.answer,
                prefix_counts=ans.counts, probes=sum(ans.counts), winner=ans.winner,
                calls=int(paid),tokens=(root['prompt']+root['output']) if paid else 0,
                usd=root['cost'] if paid else 0)


def summary(rows):
    counts = [r['probes'] for r in rows]
    return dict(solved=sum(r['witness'] is not None for r in rows), probes=sum(counts),
                mean_probes=statistics.mean(counts),median_probes=statistics.median(counts),
                families={f:sum(r['family']==f and r['witness'] is not None for r in rows)
                          for f in sorted({r['family'] for r in rows})},
                **{k:sum(r[k] for r in rows) for k in ('tokens','calls','usd')})


def evaluate_search(data):
    # A finite ceiling is one more than the maximum number of prefixes, without pruning.
    full = []
    for case in data:
        s = case[0]['spec']
        count = s['bins'] ** (len(s['weights'])+1) if 'bins' in s else 2**s['n']
        r = one(case,'blind',count)
        if r['witness'] is None:
            raise ValueError('Infeasible input')
        full.append(r)
    totals, outcomes, deltas = {}, {}, {}
    for cap in LIMITS:
        results = {m:[one(c,m,cap) for c in data] for m in MODES}
        totals[cap] = {m:summary(rows) for m,rows in results.items()}
        outcomes[cap] = results
        deltas[cap] = {}
        for m in MODES[1:]:
            changes = [int(x['witness'] is not None)-int(b['witness'] is not None)
                       for x,b in zip(results[m],results['blind'])]
            deltas[cap][m] = dict(gained=changes.count(1),lost=changes.count(-1))
        for ref,alt in zip(full,results['alternate']):
            if ref['probes'] <= cap//2 and alt['witness'] is None:
                raise ValueError('Reserve invariant failed')
    return dict(totals=totals, deltas=deltas, outcomes=outcomes, full=full,
                full_summary=summary(full))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    for name in ('extension.sha256','data.sha256','plan.sha256','locked.sha256'):
        check_manifest(name)
    result = evaluate_search(read('test'))
    path = HERE/'search_results.json'
    if args.check:
        if path.read_text()!=render(result):
            raise ValueError('Search drift')
    else:
        with path.open('x') as out:
            out.write(render(result))
    for k,v in result['totals'].items():
        print(k,{m:(r['solved'],r['probes']) for m,r in v.items()},result['deltas'][k])
    print('full', result['full_summary'])
