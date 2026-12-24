"""Report project-weighted effects, including failures and ties, without inference."""
import argparse
import asyncio
import csv
import json
from collections import defaultdict
from itertools import product
from statistics import mean

from pathlib import Path

from .study import ARMS, BASE, check, digest, encode, grade, inputs, manifest, read


def progress():
    # A progress line is weaker evidence than a source and rerunnable grade.
    seen = defaultdict(dict)
    for line in (BASE/'progress.txt').read_text().splitlines():
        key, arm, ok, calls, aux, delivered = line.split()
        assert ok in ('True','False') and arm in ARMS and arm not in seen[key]
        seen[key][arm] = (ok == 'True', int(calls), int(aux), int(delivered))
    return seen


def records():
    frozen = (BASE/'manifest.json').read_bytes()
    seen = progress()
    assert digest(frozen) == '962cb681fecbb85dc3bb21a9f174c25ef6fa4294b0b4f9f4ebaaccd77fd5f84c'
    assert set(seen) == {k for k,_,_ in inputs()}
    for key, source, order in inputs():
        path = BASE/'runs'/f'{key}.json'
        assert path.with_suffix('.started').read_text() == digest(frozen)
        assert list(seen[key]) == order[:len(seen[key])]
        if not path.exists():
            assert (key, len(seen[key])) in [('1-portfolio',2), ('1-scaling',1)]
            continue
        rows = read(path)
        assert [x['arm'] for x in rows] == order
        for r in rows:
            check(r)
            assert seen[key][r['arm']] == (r['accepted'],r['calls'],len(r['adviser_inputs']),r['delivered'])
            assert (r['case'], r['rep'], r['source']) == (source['case'], source['rep'], source['sha256'])
        yield key, {r['arm']: r for r in rows}


def compare(blocks, other):
    by_case = defaultdict(list)
    for _, v in blocks:
        a, b = v['advice'], v[other]
        by_case[a['case']].append(a['accepted'] - b['accepted'])
    differences = [mean(ds) for ds in by_case.values()]
    null = [abs(sum(s*d for s,d in zip(signs, differences)))
            for signs in product([-1,1],repeat=len(differences))]
    gap = abs(sum(differences))
    return dict(projects=len(differences), delta=mean(differences),
                p=mean(x >= gap for x in null), differences=dict(by_case),
                wins=sum(d>0 for ds in by_case.values() for d in ds),
                losses=sum(d<0 for ds in by_case.values() for d in ds))


def summarize(blocks):
    paired = {a:compare(blocks,a) for a in ('masked','solo')}
    lo,hi = sorted(paired.values(),key=lambda x:x['p'])
    lo['holm'] = min(1.,lo['p']*2)
    hi['holm'] = max(lo['holm'],hi['p'])
    groups = {}
    actual = dict(cost=0., calls=0, tokens=0)
    for a in ARMS:
        rr = [v[a] for _,v in blocks]
        for k in actual:
            actual[k] += sum(r[k]-r['replay'][k] for r in rr)
        groups[a] = dict(n=len(rr), accepted=sum(r['accepted'] for r in rr),
                         verified=sum(r['accepted'] and r['public'] and r['status']=='done' for r in rr),
                         public=sum(r['public'] for r in rr), calls=sum(r['calls'] for r in rr),
                         cost=round(sum(r['cost'] for r in rr),8), tokens=sum(r['tokens'] for r in rr),
                         delivered=sum(r['delivered']>0 for r in rr),
                         domains={d:sum(r['accepted'] for r in rr if r['domain']==d)
                                  for d in ('swe','ml','math')},
                         failed_requests=sum(r['failed_requests'] for r in rr),
                         estimated=sum(r['estimated'] for r in rr))
    actual['cost'] = round(actual['cost'],8)
    comparability = {}
    for key,v in blocks:
        a,b = v['advice'],v['masked']
        comparability[key] = dict(same_inputs=a['adviser_inputs']==b['adviser_inputs'],
            same_summary=bool(a['advice']) and a['advice']==b['advice'],
            delivered=a['delivered']>0, hidden=b['matched_text']==0 and b['delivered']==0,
            api_clean=all(not r['failed_requests'] for r in v.values()))
    kept = [(k,v) for k,v in blocks if all(comparability[k].values())]
    sensitivity = {a:compare(kept,a) for a in paired} if kept else {}
    return dict(groups=groups, paired=paired, physical=actual, audit=comparability,
                clean_triples=len(kept), sensitivity=sensitivity)


def report(blocks):
    seen = progress()
    complete = {k for k,_ in blocks}
    out = summarize(blocks)
    # One stochastic pair can measure a contrast, never identify an individual
    # causal probability. Preserve ties, including identical submitted files.
    out['interventions'] = {}
    for key, rows in blocks:
        a, b, s = (rows[x] for x in ('advice','masked','solo'))
        out['interventions'][key] = dict(
            summary_sha256=digest(a['advice'].encode()), characters=len(a['advice']),
            exposures=a['delivered'], same_submission=a['sha256']==b['sha256'],
            visible_minus_masked=int(a['accepted'])-int(b['accepted']),
            visible_minus_solo=int(a['accepted'])-int(s['accepted']),
            extra_tokens_vs_masked=a['tokens']-b['tokens'],
            extra_tokens_vs_solo=a['tokens']-s['tokens'])
    out['incomplete'] = {k:{a:(v[a][0] if a in v else None) for a in ARMS}
                         for k,v in seen.items() if k not in complete}
    out['bounds_including_log_only'] = {}
    for a in ARMS:
        low = sum(v[a][0] for v in seen.values() if a in v)
        out['bounds_including_log_only'][a] = [low,low+sum(a not in v for v in seen.values())]
    return out


async def verify(blocks, data):
    frozen = read(BASE/'manifest.json')
    current = json.loads(manifest(data))
    # Regrading uses the original evaluator, data and settings, not live inference.
    for key in frozen.keys() - {'harness'}:
        assert current[key] == frozen[key], key
    for key, rows in blocks:
        for r in rows.values():
            verdict = await grade(r['case'],r['answer'],data)
            assert (verdict['ok'],verdict.get('scores'),verdict.get('axioms')) == (
                    r['accepted'],r['scores'],r['axioms']), (key,r['arm'])
        print(key, 'verified', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', type=Path, metavar='DATA')
    args = parser.parse_args()
    blocks = list(records())
    if args.verify:
        asyncio.run(verify(blocks,args.verify))
    summary = report(blocks)
    (BASE/'report.json').write_bytes(encode(summary))
    with (BASE/'results.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['trial','domain','arm','accepted','public','status','stop','calls','tokens',
                         'cost','replay_cost','main_calls','aux_calls','delivered','failed_requests','sha256'])
        for key,v in blocks:
            for a,r in v.items():
                writer.writerow([key,r['domain'],a,int(r['accepted']),int(r['public']),r['status'],r['stop'],
                                 r['calls'],r['tokens'],r['cost'],round(r['replay']['cost'],8),
                                 r['budget']['main_calls'],r['budget']['auxiliary_calls'],r['delivered'],
                                 r['failed_requests'],r['sha256']])
    print(encode({k:v for k,v in summary.items() if k not in ('audit','interventions')}).decode())


if __name__ == '__main__':
    main()
