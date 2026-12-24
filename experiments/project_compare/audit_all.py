"""Verify frozen inputs, replay all artifacts and record failure categories. No inference."""
import argparse
import asyncio
import ast
from collections import Counter
import json
from pathlib import Path
import tempfile

from . import run, analysis, diagnostic, corrected, evaluate
from .projects import BASE, build, digest

STUDIES={'primary':(BASE,run),'diagnostic':(diagnostic.FOLDER,diagnostic),'corrected':(corrected.FOLDER,corrected)}

def classify(result):
    if result['ok']:
        return 'pass'
    s=result['output']
    if 'missing or oversized' in s:
        return 'missing'
    if result.get('scores'):
        return 'threshold'
    if s.startswith(('Forbidden','Unexpected import')):
        return 'static'
    if s.startswith('SyntaxError'):
        return 'syntax'
    if 'AssertionError' in s:
        return 'assertion'
    if 'error:' in s or 'indented proof' in s:
        return 'proof'
    return 'runtime'

def inspect_trace(r):
    edited_attempt=edited_ok=postpass=unchanged=checks=0
    failed=False
    dirty=True
    for actor,action,ok in r['trace']:
        if actor!='main': continue
        if action=='check':
            checks+=1
            if failed and not dirty: unchanged+=1
            if ok and failed: postpass+=1
            failed=not ok
            dirty=False
        if action=='edit' and failed:
            edited_attempt+=1
            edited_ok+=int(ok)
            dirty|=ok
    return dict(checks=checks,repairs=edited_attempt,edited=edited_ok,
                rechecked_unchanged=unchanged,recovered=postpass)

async def sensitivity(r,data):
    if r['case']!='click' or not r['answer'] or '__name__' not in r['answer']:
        return None
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        p=build(root,'click',data)
        code=r['answer']
        # Narrow, offline audit of only the literal expression type(value).__name__.
        # The executed artifact is unchanged. Check every other node as before.
        if evaluate.validate(p,code)!='Forbidden attribute __name__':return None
        tree=ast.parse(code)
        target=ast.parse('type(value).__name__',mode='eval').body
        if any(ast.dump(n)!=ast.dump(target) for n in ast.walk(tree)
                if isinstance(n,ast.Attribute) and n.attr=='__name__'):
            return None
        if evaluate.validate(p,code.replace('type(value).__name__',"'type'")):return None
        (root/p.target).write_text(code)
        result=await evaluate.execute(p,root,(root/'public.py').read_text()+evaluate.EXTRA['click'])
        return result['ok']

async def verify(name,data,*,replay=True):
    folder,mod=STUDIES[name]
    version=mod.freeze(data)
    if version!=(folder/'manifest.json').read_bytes():
        raise AssertionError('Changed frozen inputs')
    rows=[]
    report=json.loads((folder/'report.json').read_text())
    for verdict,(case,rep,arm) in zip(report['verdicts'],run.plan(),strict=True):
        f=folder/'runs'/f'{rep}-{case}-{arm}.json'
        row=json.loads(f.read_text())
        assert (case,rep,arm)==(row['case'],row['rep'],row['arm'])==(verdict['case'],verdict['rep'],verdict['arm'])
        assert row['manifest']==digest(version)==f.with_suffix('.started').read_text()
        assert row['sha256']==verdict['sha256']==digest(row['answer'].encode())
        u=row['usage']
        assert u['model']==run.COMMON['model'] and set(u['endpoints_used'])=={'PrimeIntellect'}
        assert u['calls']==sum(u['endpoints_used'].values())<=len(row['admitted'])<=run.MAX_CALLS
        assert u['tokens']<=row['token_budget']['accounted']<=run.COMMON['max_total_tokens']
        assert row['token_budget']['reserved']==0 and u['cost']<=run.COMMON['max_cost_usd']
        assert row['seconds']<=run.COMMON['max_wall_seconds']
        assert (arm=='solo')==(len(row['actors'])==1)
        if arm!='solo':
            assert len(row['actors'])>=4 and row['peak']>1
        if name!='primary':
            assert sum(a!='main' for a in row['admitted'])<=6
        if replay:
            result=await evaluate.grade(case,row['answer'],data)
            assert result['ok']==verdict['accepted']
            assert result.get('scores')==verdict['scores'] and result.get('axioms')==verdict['axioms']
            row['reason']=classify(result)
            row['relaxed_click']=await sensitivity(row,data)
        row.update(verdict)
        row['trace_stats']=inspect_trace(row)
        rows.append(row)
    assert analysis.summarize(rows)==report['summary']
    return rows

async def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('--study',choices=STUDIES,nargs='+',default=list(STUDIES))
    args=parser.parse_args()
    for study in args.study:
        rows=await verify(study,args.data)
        fields=('case','rep','arm','reason','relaxed_click','trace_stats','sha256')
        outcomes=[{k:r[k] for k in fields} for r in rows]
        result=(json.dumps(outcomes,indent=2)+'\n').encode()
        target=STUDIES[study][0]/'checks.json'
        if target.exists():
            assert target.read_bytes()==result
        else:
            target.write_bytes(result)
        print(study,len(rows),Counter(r['reason'] for r in rows),
              Counter(r['relaxed_click'] for r in rows),flush=True)

if __name__=='__main__':
    asyncio.run(main())
