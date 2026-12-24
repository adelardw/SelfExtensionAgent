"""Independent acceptance in fresh, read-only workspaces, without model access."""
import ast
import asyncio
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from src.coding.harness import Workspace
from src.coding.lean import verify
from .projects import build, library, dataset, SEEDS, HEADER, ML_SCRIPT, PROOFS

EXTRA = {
    'starlette':"""from urllib.parse import parse_qsl
u=URL('https://demo.test:8443/path?tag=1&x=3&y=&x=4&tag=2#a')
before=str(u)
d={'tag':['a+b','&', 'π', ''],'k':['?','x y'],'unused':None}
v=patch(u,d)
assert str(u)==before and d['tag'][0]=='a+b'
assert v.fragment=='a' and v.path=='/path' and v.netloc==u.netloc
assert parse_qsl(v.query,keep_blank_values=True)==[('x','3'),('y',''),('x','4'),('tag','a+b'),('tag','&'),('tag','π'),('tag',''),('k','?'),('k','x y')]
assert str(patch(URL('/a?x=3&x=5#h'), {'x':None}))=='/a#h'
assert str(patch(URL('/a?x=3&x=5#h'), {}))=='/a?x=3&x=5#h'
assert parse_qsl(patch(URL('/r?a%20b=c'),{'a b':['42']}).query)==[('a b','42')]
""",
    'httpx':"""for status in (429,503):
    for text, value in [('0',0),(' 007 ',7),('-5',None),('+1',None),('3.2',None),('1_2',None),('',None),('Thu, 01 Jan 1970 00:00:00 GMT',0), ('Mon, 01 Jan 2024 00:00:06',None), ('Mon, 01 Jan 2024 02:00:06 +0200',6)]:
        assert run(status,text)==value, (text,run(status,text))
    assert retry_delay(httpx.Response(status),t,120) is None
    r=httpx.Response(status,headers=[('Retry-After','5'),('retry-after','4')])
    assert retry_delay(r,t,60) is None
    r=httpx.Response(status,headers={'RETRY-AFTER':'Mon, 01 Jan 2024 00:00:06 GMT'})
    before=r.headers.raw
    assert retry_delay(r,t.replace(microsecond=999999),120)==6
    assert retry_delay(r,t,0)==0 and r.headers.raw==before
assert run(504,'3') is None
""",
    'click':"""from click.testing import CliRunner
@click.command()
@click.option('--window',type=d)
def run(window):
    click.echo(window)
runner=CliRunner()
for x,n in [('1m0s',60),('01h004m8s',3848),('0s',0),(' 6s ',6),('99m',5940),('1h75s',3675)]:
    result=runner.invoke(run,['--window',x])
    assert result.exit_code==0 and result.output.strip()==str(n)
assert d.convert(27,None,None)==27
for x in [False,True,'','1','-1s','4m1h','1s 2m','1s2s','2H','９s','0.2s',-1,None]:
    try: d.convert(x,None,None)
    except click.BadParameter as e: assert 'duration' in str(e).lower()
    else: raise AssertionError(x)
assert runner.invoke(run,['--window','1s2h']).exit_code==2
"""
}

def validate(project, source):
    if not source.strip() or len(source.encode())>16000:
        return 'missing or oversized artifact'
    if project.domain=='math':
        banned=r'(?i)\b(sorry|admit|axiom|unsafe|partial|set_option|elab|macro|syntax|run_tac|run_cmd|native_decide|declare_syntax_cat|import|theorem|instance|example|def|end|namespace|opaque|initialize|implemented_by)\b|#|@\['
        if re.search(banned,source) or any(t.strip() and not t.startswith('  ') for t in source.splitlines()):
            return 'Only indented proof tactics are accepted. Check indentation, escapes and forbidden commands.'
        return ''
    try:
        tree=ast.parse(source)
    except (SyntaxError,ValueError) as e:
        return 'SyntaxError '+str(e)[:160]
    allowed={'numpy','math','collections','typing','functools','itertools','statistics','operator',
             'datetime','email','re','urllib','string','__future__','decimal','time','dataclasses',
             'abc','numbers','enum','types','calendar','copy','fractions','bisect','random','heapq'}
    if project.domain=='swe':
        allowed.add(project.case)
    for n in ast.walk(tree):
        imports=([a.name for a in n.names] if isinstance(n,ast.Import) else
                 [n.module or ''] if isinstance(n,ast.ImportFrom) and not n.level else [])
        if any(m.split('.')[0] not in allowed for m in imports):
            return 'Unexpected import '+str(imports)
        if isinstance(n,ast.Name) and n.id in {'exec','eval','open','getattr','globals','locals',
                'compile','breakpoint','input','exit','quit','__import__','__builtins__'}:
            return 'Forbidden name '+n.id
        if isinstance(n,ast.Attribute) and (n.attr.startswith('__') and n.attr!='__init__'
                or n.attr in {'load','save','loadtxt','fromfile','tofile','system','fetch','ctypeslib','popen'}):
            return 'Forbidden attribute '+n.attr
    return ''

async def execute(project,root,script=None):
    session=root/'.sea'/'check'
    session.mkdir(parents=True,exist_ok=True)
    ws=Workspace(root,session,{})
    try:
        if project.domain=='math':
            body=ws.path(project.target).read_text()
            (root/'Final.lean').write_text(library(root,project.case,body))
            check='lean:Final.lean#'+PROOFS[project.case][1]+'.projectGoal'
            result=await asyncio.wait_for(verify(ws,check),35)
        else:
            ws.path('test_entry.py').write_text(script+"\nprint('ACCEPTANCE_END')\n")
            result=await ws.command([sys.executable,'-I','-B','test_entry.py'],timeout=15)
            if result['ok'] and not result['output'].strip().endswith('ACCEPTANCE_END'):
                result.update(ok=False,output='Test did not reach end')
    finally:
        ws._scratch.cleanup()
    text=result['output'].replace(str(root),'PROJECT').replace(str(Path.home()),'HOME')
    if 'sandbox_apply' in text or 'sandbox-exec:' in text or 'unavailable offline' in text:
        raise RuntimeError('Sandbox or toolchain unavailable')
    return {'ok':bool(result['ok']),'output':text[-2200:],**({'axioms':result['axioms']} if 'axioms' in result else {})}

async def grade(case, code, data, *, public=False):
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        p=build(root,case,data)
        reason=validate(p,code)
        if reason:
            return {'ok':False,'output':reason}
        (root/p.target).write_text(code)
        if p.domain=='math':
            return await execute(p,root)
        script=(root/'public.py').read_text()
        if public or p.domain=='swe':
            return await execute(p,root,script if public else script+EXTRA[case])
        import numpy as np
        scores=[]
        for seed in SEEDS:
            args,y=dataset(data,case,seed)
            np.savez(root/'features.npz',**args)
            answer=await execute(p,root,HEADER+ML_SCRIPT)
            if not answer['ok']:
                return answer
            try:
                line,=[v for v in answer['output'].splitlines() if v.startswith('PREDICTIONS ')]
                pred=json.loads(line[12:])
                if not isinstance(pred,list) or len(pred)!=len(y) or any(type(i)!=int for i in pred):
                    raise ValueError
            except (ValueError,TypeError):
                return {'ok': False,'output':'Bad prediction format'}
            scores.append(sum(i==j for i,j in zip(pred,y))/len(y))
        return {'ok':min(scores)>=(.8 if case=='karate' else .90),'scores':scores,'output':'evaluated'}
