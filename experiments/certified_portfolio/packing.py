"""Separate diagnostic cohort with manual, development-informed symmetry pruning."""
import argparse
import json
import random

from study import HERE, paired, render, read, check_manifest
from tasks import generate, validate
if (HERE/'probe_search.py').is_file():
    from probe_search import packing_prefixes, interleave
else:
    from src.coding.probe_search import packing_prefixes, interleave

ARMS = {'input':(False,False),'sorted':(True,False),'symmetric':(False,True),'both':(True,True)}


def cohort():
    def signature(spec):
        return spec['capacity'], tuple(sorted(spec['weights']))
    used = {signature(t['spec']) for t in generate() if t['family']=='pack'}
    for i in range(120):
        rng = random.Random('portfolio-residual-1/'+str(i))
        bins, capacity = 3+i%3, 18+i%7
        while True:
            weights = []
            for _ in range(bins):
                x,y = sorted(rng.sample(range(1,capacity), 2))
                weights.extend([x, y-x, capacity-y])
            rng.shuffle(weights)
            spec = dict(weights=weights,bins=bins,capacity=capacity)
            if signature(spec) not in used:
                used.add(signature(spec))
                break
        yield dict(name=f'fresh-{i:03d}',family='pack',spec=spec)


def trial(task, arm):
    counts = {}
    desc, sym = ARMS[arm]
    stream = packing_prefixes(**task['spec'], descending=desc,symmetry=sym,counters=counts)
    result = interleave([stream],lambda a:validate(task,a)=='pass',budget=128)
    if counts['scanned']-counts['skipped'] != result.counts[0]:
        raise ValueError('Probe count drift')
    return dict(name=task['name'],family=str(task['spec']['bins']),solved=int(result.answer is not None),
                witness=result.answer, probes=result.counts[0], **counts)


def attribute(arms):
    a,b,c,d = [arms[k]['solved'] for k in ARMS]
    return dict(descending=((b-a)+(d-c))/2, symmetry=((c-a)+(d-b))/2,
                interaction=d-b-c+a, joint=d-a)


def evaluate(tasks):
    outcomes = {k:[trial(t,k) for t in tasks] for k in ARMS}
    def group(b):
        info = {k:{f:sum(r[f] for r in rows if b is None or r['family']==b)
                   for f in ('solved','probes','scanned','skipped')} for k,rows in outcomes.items()}
        return dict(arms=info, credit=attribute(info))
    return dict(inputs=tasks, total=group(None),
                by_bins={b:group(b) for b in sorted({r['family'] for r in outcomes['both']})},
                primary=paired(outcomes['both'],outcomes['input']), outcomes=outcomes)


def run():
    return dict(new=evaluate(list(cohort())),
                posthoc=evaluate([t for t,_ in read('test') if t['family']=='pack']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    check_manifest('packing.sha256')
    result = run()
    path = HERE/'packing_results.json'
    if args.check:
        if path.read_text()!=render(result):
            raise ValueError('Packing mismatch')
    else:
        with path.open('x') as out:
            out.write(render(result))
    for k,v in result.items():
        print(k,v['total'],v['primary'])
