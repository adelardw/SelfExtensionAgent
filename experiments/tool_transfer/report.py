"""Replay the private acceptance checks offline and account for the shared first stage."""
import argparse
import asyncio
import json
from pathlib import Path

from src.coding.project_tools import digest as tool_hash, validate
from experiments.project_compare.projects import digest
from .run import grade, CASES, PATHS, HERE


def read(folder):
    config = json.loads((folder/'manifest.json').read_text())['config']
    results = {}
    for case in CASES:
        saved = {}
        for label in ('seed','direct','session','project','off'):
            row = json.loads((folder/f'{case}-{label}.json').read_text())
            u = row['usage']
            assert row['label'] == label and row['case'] == case
            assert row['source_hash'] == digest(row['source'].encode())
            assert row['stage'] == (1 if label in ('seed','direct') else 2)
            assert u['model'] == config['model']
            assert u['endpoints_used'] == {'PrimeIntellect':u['calls']}
            assert u['tokens'] == u['tokens_in']+u['tokens_out'] <= config['max_total_tokens']
            assert u['cost'] <= config['max_cost_usd'] and u['calls'] <= row['admissions'] <= 16
            assert not u['failed_requests']
            if label == 'seed':
                for body in row['exported']:
                    spec = json.loads(body)
                    validate(spec)
                    saved[tool_hash(spec)] = spec
                    assert spec['name'] in row['author_tools']['saved']
                    assert row['public'] and row['status']=='done'
                    calls = [e for e in row['author_tools']['events'] if e['sha256']==tool_hash(spec)]
                    assert [e['action'] for e in calls][:2] == ['make_tool','use_tool']
            seen = set()
            for a in row['actions']:
                if a['action'] in ('make_tool','use_tool') and a['ok']:
                    receipt = a['receipt']
                    key = receipt['sha256']
                    if receipt['reused']:
                        assert label=='project' and key in saved and a['action']=='use_tool'
                    elif a['action']=='use_tool':
                        assert key in seen
                    else:
                        seen.add(key)
            results[case,label] = row
    return results


def totals(rows):
    return dict(n=len(rows), public=sum(r['public'] for r in rows),
                estimated_runs=sum(bool(r['usage']['cost_estimated']) for r in rows),
                acceptance=sum(r['accept'] for r in rows),
                delivered=sum(r['accept'] and r['status']=='done' and r['public'] for r in rows),
                created=sum(any(e['action']=='make_tool' and e['ok'] for e in r['actions']) for r in rows),
                used=sum(any(e['action']=='use_tool' and e['ok'] for e in r['actions']) for r in rows),
                reused=sum(any((e.get('receipt') or {}).get('reused') for e in r['actions']) for r in rows),
                seconds=round(sum(r['elapsed'] for r in rows),3),
                **{k:round(sum(r['usage'][k] for r in rows),8) for k in
                   ('tokens','calls','cost','cached_tokens','tokens_in','tokens_out')})


async def report(folder):
    results = read(folder)
    protocol=json.loads((folder/'manifest.json').read_text())
    suite=protocol.get('suite','features')
    for (case,label),row in results.items():
        check = await grade(case,row['stage'],row['source'],public=False,suite=suite)
        row['accept'] = check['ok']
    physical=[r for (case,label),r in results.items() if label not in protocol.get('imported',{})]
    assert len(physical)==protocol['physical_runs']
    summary = dict(physical=totals(physical),
        per_project={case:{k:dict(status=r['status'],public=r['public'],accept=r['accept'],
            tokens=r['usage']['tokens'],cost=r['usage']['cost']) for (c,k),r in results.items() if c==case}
            for case in CASES})
    for arm,path in PATHS.items():
        summary[arm] = totals([results[c,k] for c in CASES for k in path])
        summary[arm+'_transfer'] = totals([results[c,path[-1]] for c in CASES])
    (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(folder.name,summary['physical'])
    for arm in PATHS:
        print(arm, summary[arm])
    for case in CASES:
        print(case,[(label,row['accept']) for (c,label),row in results.items() if case==c])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path, nargs='?', default=HERE/'bounded')
    asyncio.run(report(parser.parse_args().folder))
