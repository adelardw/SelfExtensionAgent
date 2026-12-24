"""Build the comparison tables from frozen machine-readable run records."""
import csv
import json
from statistics import median

from .audit_all import STUDIES
from .run import ARMS, BASE, CASES

def load(folder):
    report=json.loads((folder/'report.json').read_text())
    rows=[]
    for v,c in zip(report['verdicts'],json.loads((folder/'checks.json').read_text()),strict=True):
        case,rep,arm=v['case'],v['rep'],v['arm']
        r=json.loads((folder/'runs'/f'{rep}-{case}-{arm}.json').read_text())
        assert r['sha256']==v['sha256']==c['sha256']
        u=r['usage']
        rows.append(dict(case=case,domain=r['domain'],rep=rep,arm=arm,accepted=v['accepted'],
            done=r['status']=='done',public=r['public_pass'],reason=c['reason'],
            file=bool(r['answer']),actors=len(r['actors']),peak=r['peak'],
            completed_workers=sum(n['status']=='done' for n in r['actors'] if n['depth']),
            main_slots=r['admitted'].count('main'),worker_slots=sum(i.startswith('mind-') for i in r['admitted']),
            controller_slots=sum(i.startswith(('observer-','decision-')) for i in r['admitted']),
            tokens=u['tokens'],output=u['tokens_out'],cached=u['cached_tokens'],cost=u['cost'],
            estimated=u['cost_estimated'],rejected=u['failed_requests'],seconds=r['seconds'],calls=u['calls'],
            direct=any(x['ledger'] for x in r['receipts']),
            shared=any(x['shared'] or x['findings'] for x in r['receipts']),
            **c['trace_stats'],sha256=c['sha256']))
    return rows

def make():
    records=[]
    for name,(folder,_) in STUDIES.items():
        rows=load(folder)
        for r in rows:
            records.append(dict(series=name,**r))
        print(name)
        for arm in ARMS:
            rr=[r for r in rows if r['arm']==arm]
            print(arm,' '.join(k+'='+str(round(sum(r[k] for r in rr),8)) for k in (
                'accepted','done','public','file','completed_workers','calls','tokens','cost','estimated',
                'rejected','shared','repairs','edited','rechecked_unchanged','recovered')),
                'checked',sum(bool(r['checks']) for r in rr),'median slots',median(r['main_slots'] for r in rr))
        for case in CASES:
            print(case,*(sum(r['accepted'] for r in rows if r['arm']==a and r['case']==case) for a in ARMS))
    with (BASE/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    print('Combined',sum(r['calls'] for r in records),sum(r['tokens'] for r in records),
          round(sum(r['cost'] for r in records),8))

if __name__=='__main__':
    make()
