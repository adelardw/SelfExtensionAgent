"""Balanced blocks. One fresh CodingHarness.run per assignment. No candidate supplied."""
import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from src.coding.budget import BudgetExceeded
from src.coding.decision import Branch
from src.coding.harness import CodingHarness, Workspace
from src.coding.model import OpenRouterModel
from src.coding.orchestration import Orchestrator
from src.coding.supervisor import _active
from src.runtime import hitl, run_context
from src.security.integrity import inspect, source_hashes
from .projects import BASE, CASES, DATA, VERSIONS, build, digest
from .evaluate import grade

ARMS=('solo','flat','adaptive')
REPEATS=2
MAX_CALLS=16
COMMON=dict(backend='openrouter',model='qwen/qwen3.5-9b',provider_only=['primeintellect/bf16'],
    max_input_usd_per_million=.12,max_output_usd_per_million=.20,max_cost_usd=.014,
    max_total_tokens=96000,max_wall_seconds=86400,max_output_tokens=1700,cloud_context_tokens=49152,
    max_turns=MAX_CALLS,timeout_seconds=70,provider_retries=0,temperature=.2,
    structured_output='auto',action_protocol='tools',planning='adaptive',learn=False,
    supervisor_review=False,allow_web=False,trajectory_logging=False,navigation={'backend':'lexical'},
    source_prefetch_bytes=3000,checks={'public':['public']},required_checks=['public'],
    context_target_bytes=8500,max_failed_checks=4,adaptive_tools=True,stall_turns=7)
COMMON_TOOLS=frozenset('read search tree grep context evidence edit write check'.split())
ROLES=(
    ('inspect','Identify the most useful existing API or lemma and its exact signature.'),
    ('reason','Propose a concrete implementation or proof with the critical steps.'),
    ('review','Look for boundary cases and likely rejection conditions.'))
CONTRACT=('Only the main actor writes the requested new file, using write, then edit if needed. '
          'The only check is named public. No external actions. After passing, finish concisely. '
          'Read-only workers should use their own task and preloaded evidence, finish with findings '
          'in at most 350 characters within three actions. Workers do not write or run checks.')

def settings(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    dynamic=arm=='adaptive'
    return dict(COMMON,context_policy='bounded' if arm=='flat' else 'adaptive',
        max_delegates=2 if dynamic else 0,
        orchestration=dict(enabled=True,variant=arm,cloud_slots=3,max_branches=3,
            max_nodes={'solo':1,'flat':4,'adaptive':7}[arm],max_depth=2 if dynamic else 1,
            worker_source_bytes=2700,mind_turns=3,root_delegation_min_observations=0,
            integration_reserve_tokens=31000,integration_reserve_usd=.004,
            isolated_writes=False,same_model=True,observer=dynamic,
            decision={'max_calls':2 if dynamic else 0},critic={'enabled':False}))

class Comparison(Orchestrator):
    """Only experiment hook. Use the actual runtime for all prompts, delegation and actions."""
    async def prepare(self,task):
        await super().prepare(task)
        self.model.on_event=self.model.observe(self.model.on_event)
        arm=self.config['variant']
        node=self.scheduler.nodes['main']
        node.ceiling &= COMMON_TOOLS | ({'share','think'} if arm=='adaptive' else set())
        if arm=='solo':
            return
        branches=[Branch(mode=role,tools=[],context='isolated' if arm=='flat' else 'auto',
            task=f'{job} Read-only advisory assignment. Return a short finding. Project objective: {task}')
            for role,job in ROLES]
        await self.delegate('Advise on the project before implementation',branches=branches)
        if arm=='adaptive':
            for n in self.scheduler.nodes.values():
                if n.parent=='main' and n.context!='isolated':
                    await self.ws.execute('context',dict(action='follow',root=n.id),readonly=True)
        self.config['root_delegation_min_observations']=1

class ProjectLab(Workspace):
    """A check always builds from the immutable package plus only the candidate."""
    async def overview(self):
        return {'paths':list(self.files())[:45],'writable':[self.project.target]}
    async def snapshot_check(self,name,network=False):
        if network or name!='public':
            return {'ok':False,'output':'Only public is registered'}
        path=self.root/self.project.target
        if not path.is_file():
            return {'ok':False,'output':'Create '+self.project.target+' first.'}
        return await grade(self.project.case,path.read_text(),self.data,public=True)
    async def execute(self,name,args,readonly=False):
        if name not in COMMON_TOOLS|{'share','think'}:
            return dict(ok=False,output='Unavailable tool')
        if name in ('edit','write'):
            edits=args.get('changes',[args])
            if (readonly or self.owner_id!='main' or not isinstance(edits,list) or
                    any(not isinstance(e,dict) or e.get('path')!=self.project.target for e in edits)):
                return dict(ok=False,output='Only main can modify '+self.project.target)
        if name=='check' and args!={'name':'public'}:
            return dict(ok=False,output='Only public is registered')
        if name=='read' and str(args.get('path','')).endswith('.npz'):
            return dict(ok=False,output='Binary feature array for the public check')
        if name=='grep' and args.get('regex'):
            return dict(ok=False,output='Only literal grep supported')
        result=await super().execute(name,args,readonly)
        if isinstance(result.get('output'),str):
            result['output']=clean(result['output'])
        return result

def clean(text):
    text=text.replace(str(Path.home()),'HOME')
    return re.sub(r'(?:/private)?/var/folders/[^ \n"\\]+','TEMP',text)

class TrialModel(OpenRouterModel):
    # All callers including workers and controller share this single object.
    def __init__(self,config,slots):
        super().__init__(config)
        if self.base!='https://openrouter.ai/api/v1':
            raise ValueError('Wrong API endpoint')
        self.slots=slots
        self.admissions=[]
        self.receipts=[]
        self.problems=[]
        self.outstanding=0
        self.parallel=0

    async def _request(self,messages,schema,effort,*,output_cap=None):
        actor=_active.get()
        serialized=json.dumps(messages,ensure_ascii=False)
        if str(Path.home()) in serialized or 'sk-or-' in serialized or '/private/var/folders/' in serialized:
            raise RuntimeError('Refused local identifiers in experiment prompt')
        if len(self.admissions)>=MAX_CALLS:
            raise BudgetExceeded('Shared call cap reached')
        self.admissions.append(actor)
        async with self.slots:
            self.outstanding+=1
            self.parallel=max(self.parallel,self.outstanding)
            try:
                return await super()._request(messages,schema,effort,output_cap=output_cap)
            except Exception as exc:
                self.problems.append([actor,type(exc).__name__,(self.provider_error or {}).get('status')])
                raise
            finally:
                self.outstanding-=1

    def observe(self,original):
        def event(kind,data):
            if kind=='request':
                # Count only the packet the runtime actually sends after packing.
                for msg in reversed(data.get('messages',[])):
                    if msg.get('role')!='user': continue
                    try:
                        packet=json.loads(msg['content'])
                    except (ValueError,TypeError):
                        continue
                    coop=packet.get('cooperation',{})
                    self.receipts.append(dict(actor=_active.get(),
                        shared=[i.get('id') for i in packet.get('shared_context',[])],
                        findings=[i.get('id') for i in coop.get('recent_findings',[])],
                        ledger=len(packet.get('subtasks',{}).get('items',[]))))
                    break
            original(kind,data)
        return event

def plan():
    for rep in range(REPEATS):
        for i,case in enumerate(CASES):
            for j in range(len(ARMS)):
                yield case,rep,ARMS[((i//3+i%3+rep)+(1 if rep==0 else -1)*j)%len(ARMS)]

def fingerprint(root):
    return digest(json.dumps({f.relative_to(root).as_posix():digest(f.read_bytes())
        for f in root.rglob('*') if f.is_file() and '.sea' not in f.parts},sort_keys=True).encode())

def manifest(data):
    from importlib.metadata import version
    if inspect()['status']!='verified':
        raise ValueError('Source inventory must be verified')
    if any(version(k)!=v for k,v in VERSIONS.items()):
        raise ValueError('Dependency mismatch')
    for f,h in DATA.items():
        if digest((data/f).read_bytes())!=h:
            raise ValueError('Data mismatch')
    packages={}
    for case in CASES:
        with TemporaryDirectory() as td:
            root=Path(td)
            p=build(root,case,data)
            packages[case]={'fingerprint':fingerprint(root),'domain':p.domain,'goal':p.goal,
                            'target':p.target,'reference':p.reference}
    return {'experiment':{f:digest((BASE/f).read_bytes()) for f in
                          ('projects.py','run.py','evaluate.py','protocol.md','controls.py','analysis.py')},
            'harness':{k:v for k,v in source_hashes().items() if k.startswith('src/coding/')},
            'projects':packages,'versions':VERSIONS,'data':DATA,
            'settings':{a:settings(a) for a in ARMS},'max_calls':MAX_CALLS,'plan':list(plan())}

async def trial(case,rep,arm,data,slots,model_cls=TrialModel):
    with TemporaryDirectory() as td:
        root=Path(td)
        p=build(root,case,data)
        config=settings(arm)
        model=model_cls(config,slots)
        def factory(*args):
            ws=ProjectLab(*args)
            ws.project,ws.data=p,data
            return ws
        engine=CodingHarness(root,model=model,config=config,workspace_factory=factory,system_prompt=CONTRACT)
        query=(p.goal+' Source reference: '+p.reference+'. '
               +('Inspect public.py for the interface. ' if p.domain!='math' else '')
               +'Create '+p.target+' and run check public, repair as needed. Only that file may change.')
        start=time.monotonic()
        result={}
        error=''
        with run_context.request_scope(f'{case}-{rep}-{arm}','trial'):
            hitl.set_work_mode('auto')
            try:
                result=await engine.run(query,reasoning='low',session_id='project')
            except Exception as exc:
                error=type(exc).__name__
        elapsed=time.monotonic()-start
        ws=engine.workspace
        candidate=(root/p.target).read_text() if (root/p.target).is_file() else ''
        o=engine.control.orchestrator
        events=[json.loads(line) for line in (ws.directory/'supervisor.jsonl').read_text().splitlines()]
        trace=[(r['agent'],r['text'],r['ok']) for r in events if r['kind']=='action']
        actors=[dict(id=n.id,parent=n.parent,status=n.status,profile=n.initial_mode or n.mode,depth=n.depth,
                     context=n.context,tokens=n.tokens) for n in o.scheduler.nodes.values()]
        usage=model.usage()
        return dict(case=case,domain=p.domain,rep=rep,arm=arm,status=result.get('status','exception'),
            stop=result.get('completion',{}).get('state',error),seconds=round(elapsed,3),
            actors=actors,trace=trace,actions=dict(Counter(r['kind'] for r in events)),admitted=model.admissions,
            peak=model.parallel,receipts=model.receipts,problems=model.problems,decisions=o.router.calls,
            token_budget=engine.token_budget.packet(),
            usage={k:usage[k] for k in ('model','tokens_in','tokens_out','tokens','cost','calls','cached_tokens',
                'cost_estimated','endpoints_used','failed_requests','truncated_outputs')},
            public_pass='public' in ws.passed,answer=candidate,sha256=digest(candidate.encode()))

async def campaign(data,output):
    frozen=(BASE/'manifest.json').read_bytes()
    if frozen!=freeze(data):
        raise SystemExit('Manifest mismatch')
    output.mkdir(mode=0o700,parents=True,exist_ok=True)
    slots=asyncio.Semaphore(5)
    queue=asyncio.Queue()
    for case,rep,arm in plan():
        name=f'{rep}-{case}-{arm}'
        path=output/(name+'.json')
        if path.exists(): continue
        if path.with_suffix('.started').exists():
            raise RuntimeError('Unfinished run cannot be silently retried')
        queue.put_nowait((case,rep,arm,path))
    stop=asyncio.Event()
    async def worker():
        while not queue.empty() and not stop.is_set():
            case,rep,arm,path=queue.get_nowait()
            with path.with_suffix('.started').open('x') as f:
                f.write(digest(frozen))
            row=await trial(case,rep,arm,data,slots)
            row['manifest']=digest(frozen)
            if str(Path.home()) in json.dumps(row) or 'sk-or-' in json.dumps(row):
                raise RuntimeError('Unsafe log field')
            with path.open('x') as f:
                json.dump(row,f,ensure_ascii=False)
            u=row['usage']
            print(path.stem,row['status'],row['stop'],len(row['actors']),u['calls'],u['tokens'],
                  u['cost'],row['public_pass'],row['problems'][:2],flush=True)
            if not u['calls'] or u['cost']>.014 or u['tokens']>96000:
                stop.set()
    with patch('src.coding.orchestration.Orchestrator',Comparison):
        await asyncio.gather(*(worker() for _ in range(3)))
    if stop.is_set(): raise RuntimeError("Check provider or budget before continuing")

def freeze(data):
    return (json.dumps(manifest(data),indent=2,sort_keys=True,ensure_ascii=False)+'\n').encode()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('data',type=Path)
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--live',type=Path)
    g.add_argument('--freeze',action='store_true')
    args=ap.parse_args()
    if args.freeze:
        with (BASE/'manifest.json').open('xb') as f:
            f.write(freeze(args.data))
    else:
        asyncio.run(campaign(args.data,args.live))
