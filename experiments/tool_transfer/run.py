"""Paired warm/cold experiment. The only patch writer and tool author is CodingHarness."""
import argparse
import asyncio
import json
from pathlib import Path
import tempfile
import time

from src.coding.harness import CodingHarness, Workspace
from src.coding.project_tools import ACTIONS
from src.runtime import run_context, hitl
from src.security.integrity import inspect, source_hashes
from src.security.sensitive import guard_text
from experiments.project_compare import run as base, evaluate
from experiments.project_compare.corrected import menu
from experiments.project_compare.projects import VERSIONS, digest
from .tasks import assignment, FOLLOW
from .index_tasks import indexing

HERE = Path(__file__).resolve().parent
COMMON = base.settings('solo')
COMMON.update(max_turns=12, max_wall_seconds=420, max_total_tokens=64000,
              max_cost_usd=.009, max_output_tokens=2100, source_prefetch_bytes=1700, bounded_build=True)
ALLOWED = {'read','search','tree','write','edit','check','evidence','finish','plan',*ACTIONS}
CASES = tuple(FOLLOW)
PATHS = {'off':('direct','off'), 'session':('seed','session'), 'project':('seed','project')}
CONTRACT = (
    'Deliver the complete Python module with write, run check public, repair with edit if needed, '
    'then finish. Only the specified module may be changed. Limit exploration. '
    'Your Python must work independently of the harness. No external actions.')
EXPERIMENT = (
    ' Start with use_tool on a new edge case if a relevant saved helper exists. Otherwise first '
    'call make_tool to design ONE small reusable JavaScript helper for a subproblem of your choice. '
    'Use js_body with data as the only input variable. Invent exactly two short input/expected tests. '
    'Exercise your helper with use_tool on a new edge case. Then implement the standalone Python module. '
    'If helper setup fails twice move on to the module.')


class Model(base.TrialModel):
    """Fixed intersection, no synthetic actions, retries or guidance based on test results."""
    async def _request(self, messages, schema, effort, *, output_cap=None):
        guard_text(json.dumps(messages))
        return await super()._request(messages, menu(schema, ALLOWED), effort, output_cap=output_cap)


async def grade(case, stage, source, *, public, suite='features'):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        p, extra = (indexing if suite=='index' else assignment)(root, case, stage)
        error = evaluate.validate(p, source)
        if error:
            return dict(ok=False, output=error)
        (root/p.target).write_text(source)
        script = (root/'public.py').read_text()
        return await evaluate.execute(p, root, script if public else script + extra)


class Lab(base.ProjectLab):
    async def snapshot_check(self, name, network=False):
        if name != 'public' or network:
            return dict(ok=False, output='Only public is registered')
        path = self.root/self.project.target
        return await grade(self.project.case, self.stage, path.read_text() if path.is_file() else '',
                           public=True, suite=self.suite)

    async def execute(self, name, args, readonly=False):
        if name in ACTIONS:
            result = await Workspace.execute(self, name, args, readonly)
        elif name in ALLOWED:
            result = await super().execute(name, args, readonly)
        else:
            return dict(ok=False, output='Not available in experiment')
        if not readonly:
            entry = dict(action=name, ok=result['ok'])
            if name in ACTIONS:
                entry.update(args=args, output=result['output'][:1000], receipt=result.get('project_tool'))
            elif name == 'check':
                entry['output'] = result['output'][-500:]
            self.audit.append(entry)
        return result


def fingerprint():
    names = ['src/coding/', 'src/security/']
    hashes = {k:v for k,v in source_hashes().items() if any(k.startswith(n) for n in names)}
    for file in (Path(__file__), HERE/'tasks.py', HERE/'index_tasks.py', Path(base.__file__), Path(evaluate.__file__),
                 Path(base.__file__).with_name('projects.py'), Path(base.__file__).with_name('corrected.py')):
        hashes[file.parent.name+'/'+file.name] = digest(file.read_bytes())
    return digest(json.dumps(hashes,sort_keys=True).encode())


def manifest(reasoning='low',suite='features',optional=False):
    config = dict(COMMON, max_output_tokens=4096 if reasoning=='medium' else COMMON['max_output_tokens'])
    if suite=='index':
        config.update(max_cost_usd=.005, max_total_tokens=40000, max_turns=9, max_output_tokens=1100)
    return dict(config=config, reasoning=reasoning, suite=suite, optional=optional,
                versions={k:VERSIONS[k] for k in CASES}, fingerprint=fingerprint(),
                paths=PATHS, physical_runs=5*len(CASES), cap_usd=round(5*len(CASES)*config['max_cost_usd'],4))


def save(file, value):
    body = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)
    guard_text(body)
    if base.clean(body) != body:
        raise ValueError('Refused local identifiers in results')
    with file.open('x') as out:
        out.write(body+'\n')


async def trial(folder, case, label, slots, protocol):
    stage = 1 if label in ('seed','direct') else 2
    mode = {'seed':'project','direct':'off'}.get(label,label)
    out = folder/f'{case}-{label}.json'
    if out.exists():
        return
    with tempfile.TemporaryDirectory() as tmp, run_context.request_scope(f'{case}-{label}', 'trial'):
        root = Path(tmp)
        hitl.set_work_mode('auto')
        suite = protocol['suite']
        p, _ = (indexing if suite=='index' else assignment)(root,case,stage)
        if label == 'project':
            # Only exact registry bytes from a successful seed. No edit, history or test verdict.
            import hashlib
            from src.coding.project_tools import ProjectTools
            tools = ProjectTools(root,'project')
            directory = root/'.sea/project-tools'/tools.owner
            for body in json.loads((folder/f'{case}-seed.json').read_text())['exported']:
                (directory/(hashlib.sha256(body.encode()).hexdigest()+'.json')).write_text(body)
        config = dict(protocol['config'], project_tools=mode)
        model = Model(config, slots)
        actions = []
        def factory(*args):
            ws = Lab(*args)
            ws.project, ws.stage, ws.audit = p, stage, actions
            ws.suite = suite
            return ws
        engine = CodingHarness(root, model=model, config=config, workspace_factory=factory, system_prompt=CONTRACT)
        request = EXPERIMENT
        if suite=='index':
            request += (' Keep the helper tiny. Pick a reusable operation on a single class name. '
                        'Use two tiny synthetic tests with scalar inputs, then try a real name from this package.')
        query = (p.goal+' Source reference: '+p.reference+'. Public interface tests in public.py. '
                 'Create '+p.target+' and run check public. Only that file may change.'
                 + (request if mode!='off' and not protocol['optional'] else ''))
        out.with_suffix('.started').touch(exist_ok=False)
        start = time.monotonic()
        result = {}
        error = ''
        try:
            result = await engine.run(query, reasoning=protocol['reasoning'], session_id='solution')
        except Exception as exc:
            error = type(exc).__name__
        elapsed = round(time.monotonic()-start,3)
        source = (root/p.target).read_text() if (root/p.target).is_file() else ''
        exported = [f.read_text() for f in sorted((root/'.sea/project-tools').glob('*/*.json'))]
        usage = model.usage()
        row = dict(case=case, stage=stage, label=label, mode=mode, actions=actions,
                   status=result.get('status','exception'), stop=result.get('completion',{}).get('state',error),
                   public='public' in engine.workspace.passed, author_tools=result.get('project_tools',{}),
                   exported=exported, source=source, source_hash=digest(source.encode()),
                   elapsed=elapsed, admissions=len(model.admissions), problems=model.problems,
                   usage={k:usage[k] for k in ('model','tokens_in','tokens_out','tokens','cost','calls',
                       'cached_tokens','cost_estimated','endpoints_used','failed_requests','truncated_outputs',
                       'reasoning_tokens','reasoning_usage_calls')})
        save(out,row)
        print(case,label,row['status'],row['stop'],row['public'],usage['tokens'],usage['cost'],
              ' '.join(x['action']+('' if x['ok'] else '!') for x in actions), flush=True)


async def run(folder, reasoning, suite, optional):
    if inspect()['status']!='verified':
        raise ValueError('Review integrity first')
    folder.mkdir(exist_ok=True, parents=True)
    path=folder/'manifest.json'
    protocol = manifest(reasoning,suite,optional)
    if not path.exists():
        save(path, protocol)
    if json.loads(path.read_text())!=json.loads(json.dumps(protocol)):
        raise ValueError('Changed protocol')
    slots = asyncio.Semaphore(3)
    async def series(i, case):
        order = ['session','project','off']
        for label in (['seed','direct'] if i%2==0 else ['direct','seed']) + order[i:]+order[:i]:
            await trial(folder,case,label,slots,protocol)
    await asyncio.gather(*(series(i,k) for i,k in enumerate(CASES)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reasoning', choices=('low','medium'), default='low')
    parser.add_argument('--optional',action='store_true',help='Use identical task text in all arms, without requesting tools.')
    parser.add_argument('--suite', choices=('features','index'), default='features')
    parser.add_argument('--live', type=Path, help='New output directory. Calls OpenRouter.')
    args=parser.parse_args()
    if args.live:
        asyncio.run(run(args.live, args.reasoning, args.suite, args.optional))
    else:
        print(json.dumps(manifest(args.reasoning,args.suite,args.optional),indent=2))
