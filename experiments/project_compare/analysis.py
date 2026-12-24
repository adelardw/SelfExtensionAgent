"""Replay all final files in fresh workspaces. No model calls."""
import argparse
import asyncio
from itertools import product
import json
from pathlib import Path
from statistics import mean,median

from .projects import BASE, CASES, digest
from .evaluate import grade
from .run import ARMS, REPEATS, MAX_CALLS, COMMON, freeze, plan

def compare(rows,baseline):
    scores={(r['case'],r['rep'],r['arm']):int(r['accepted']) for r in rows}
    pairs=[(scores[c,i,'adaptive'],scores[c,i,baseline]) for c in CASES for i in range(REPEATS)]
    diffs=[sum(scores[c,i,'adaptive']-scores[c,i,baseline] for i in range(REPEATS)) for c in CASES]
    flips=[abs(sum(x*y for x,y in zip(diffs,s))) for s in product((-1,1),repeat=len(diffs))]
    return dict(delta=round(sum(diffs)/len(pairs),6),wins=sum(a>b for a,b in pairs),
                ties=sum(a==b for a,b in pairs),losses=sum(a<b for a,b in pairs),
                p=sum(x>=abs(sum(diffs)) for x in flips)/len(flips),differences=diffs)

def summarize(rows):
    if len(rows)!=len(list(plan())) or set(plan())!={(r['case'],r['rep'],r['arm']) for r in rows}:
        raise ValueError('Missing or duplicated cells')
    def stats(rr):
        cost=sum(r['usage']['cost'] for r in rr)
        return dict(n=len(rr),accepted=sum(r['accepted'] for r in rr),done=sum(r['status']=='done' for r in rr),
            public=sum(r['public_pass'] for r in rr),verified_done=sum(r['accepted'] and r['public_pass'] and r['status']=='done' for r in rr),
            median_seconds=round(median(r['seconds'] for r in rr),2),cost=round(cost,8),
            uncached=sum(r['usage']['tokens_in']-r['usage']['cached_tokens'] for r in rr),
            **{k:sum(r['usage'][k] for r in rr) for k in ['calls','tokens_in','tokens_out','cached_tokens','failed_requests']},
            with_transport_error=sum(r['infra'] for r in rr),with_findings=sum(any(t['findings'] for t in r['receipts']) for r in rr),
            with_shared=sum(any(t['shared'] for t in r['receipts']) for r in rr),
            with_ledger=sum(any(t['ledger'] for t in r['receipts']) for r in rr),
            parallel=sum(r['peak']>1 for r in rr),nodes=sum(len(r['actors']) for r in rr),
            routing=sum(r['decisions'] for r in rr),nested=sum(any(n['depth']>1 for n in r['actors']) for r in rr))
    filters={'all':lambda r:True}
    for domain in ('swe','ml','math'):
        filters[domain]=lambda r,d=domain:r['domain']==d
    for i in range(REPEATS):
        filters['rep'+str(i)]=lambda r,j=i:r['rep']==j
    groups={k:{a:stats([r for r in rows if r['arm']==a and cond(r)]) for a in ARMS}
            for k,cond in filters.items()}
    paired={a:compare(rows,a) for a in ARMS[:-1]}
    lo,hi=sorted(paired.values(),key=lambda d:d['p'])
    lo['holm']=min(1,2*lo['p'])
    hi['holm']=max(lo['holm'],hi['p'])
    hurdle=all(p['holm']<.05 for p in paired.values()) and all(
        d['adaptive']['accepted']>d[a]['accepted'] for d in groups.values() for a in ARMS[:-1])
    return dict(groups=groups,paired=paired,hurdle=hurdle)

async def audit(data,folder):
    payload=freeze(data)
    if payload!=(BASE/'manifest.json').read_bytes():
        raise ValueError('Manifest mismatch')
    rows=[]
    for case,rep,arm in plan():
        r=json.loads((folder/f'{rep}-{case}-{arm}.json').read_text())
        u=r['usage']
        if (case,rep,arm)!=(r['case'],r['rep'],r['arm']) or r['manifest']!=digest(payload):
            raise ValueError('Identity mismatch')
        if digest(r['answer'].encode())!=r['sha256']:
            raise ValueError('Changed artifact')
        if (u['model']!=COMMON['model'] or u['tokens']>COMMON['max_total_tokens']
            or u['cost']>COMMON['max_cost_usd'] or len(r['admitted'])>MAX_CALLS
            or set(u['endpoints_used'])-{'PrimeIntellect'}):
            raise ValueError('Resource or provider mismatch')
        verdict=await grade(case,r['answer'],data)
        r['accepted']=verdict['ok']
        r['scores']=verdict.get('scores')
        r['axioms']=verdict.get('axioms')
        r['infra']=bool(u['failed_requests'] or u['cost_estimated'] or not u['calls']
                     or any(exc.endswith(('Timeout','ConnectError','ProtocolError')) for _,exc,_ in r['problems']))
        rows.append(r)
        print(case,rep,arm,r['accepted'],r['scores'] or '',flush=True)
    return dict(rows=rows,summary=summarize(rows))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('runs',type=Path)
    parser.add_argument('report',type=Path)
    args=parser.parse_args()
    out=asyncio.run(audit(args.data,args.runs))
    with args.report.open('x') as f:
        json.dump({'summary':out['summary'],'verdicts':[
            {k:r[k] for k in ('case','rep','arm','sha256','accepted','scores','axioms','infra')} for r in out['rows']]},f,indent=2)
    print(out['summary']['groups']['all'],out['summary']['paired'])
