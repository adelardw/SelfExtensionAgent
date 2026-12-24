"""Prospective paired executions. Hidden evaluators have no path back into inference."""
import argparse
import asyncio
import copy
import json
import tempfile
import time
from pathlib import Path

from experiments.project_compare import evaluate
from experiments.project_compare import run as base
from experiments.project_compare.projects import build, digest
from experiments.swarm_trials import compose, fresh
from experiments.tool_transfer import run as tt
from src.coding.harness import CodingHarness
from src.runtime import hitl, run_context

ARMS = ('solo', 'flat', 'adaptive')
STANDARD = tuple((name, 1) for name in base.CASES)
SUITES = {'projects': STANDARD, 'transfer': tuple((name, 2) for name in tt.CASES),
          'fresh': tuple((name, 3) for name in fresh.CASES),
          'compose': (('compose', 4),),
          'followup': (('compose', 4), ('starlette', 1), ('httpx', 1)),
          'control': tuple((name, 0) for name in tt.CASES)}
PROMPT = ('Deliver the requested single file. Inspect relevant interfaces only. Write concise complete '
          'content without markdown or placeholders, check public, repair failing checks, then finish. '
          'No other files, no external actions. Respect edge cases outside the examples. '
          'For Python use only NumPy, the target package and standard math, parsing and data modules.')


def config(arm, effort='low'):
    cfg = copy.deepcopy(tt.COMMON)
    cfg.update(swarm_search='off' if arm == 'solo' else arm, max_delegates=int(arm != 'solo'),
               project_tools='off')
    if effort == 'auto':
        cfg.update(max_output_tokens=4096, min_request_interval_seconds=0.5)
    o = cfg['orchestration']
    o.pop('variant', None)
    o.update(max_nodes=1 if arm == 'solo' else 7, max_depth=2,
             allocation={'enabled': True, 'max_model_calls': base.MAX_CALLS,
                             'integration_calls': 8, 'consult_after': 0})
    return cfg


def setup(root, case, stage, data):
    if stage == 4:
        return compose.build(root)
    if stage == 3:
        return fresh.build(root, case)
    if stage == 1:
        return build(root, case, data)
    return (tt.indexing if stage == 0 else tt.assignment)(root, case, stage or 1)[0]


async def grade(case, stage, data, source, public):
    if stage == 4:
        return await compose.check(source)
    if stage == 3:
        return await fresh.grade(case, source, public)
    if stage == 1:
        return await evaluate.grade(case, source, data, public=public)
    return await tt.grade(case, stage or 1, source, public=public,
                          suite='index' if stage == 0 else 'features')


class Lab(base.ProjectLab):
    async def preview_candidate(self, name, path, source):
        if name != 'public' or path != self.project.target:
            raise ValueError('Unregistered preview')
        return await grade(self.project.case, self.stage, self.data, source, True)

    async def snapshot_check(self, name, network=False):
        if network or name != 'public':
            return {'ok': False, 'output': 'Only public is registered'}
        path = self.path(self.project.target)
        return await self.preview_candidate(name, self.project.target, path.read_text() if path.is_file() else '')


def protocol(data, suite, effort):
    inventory = base.manifest(data)
    cases = SUITES[suite]
    plan = [(case, stage, ARMS[(i+i//3+j) % 3])
            for i, (case, stage) in enumerate(cases) for j in range(3)]
    return {'suite': suite, 'plan': plan, 'prompt': PROMPT, 'effort': effort,
                **({'suite_hash': fresh.fingerprint()} if suite == 'fresh' else {}),
                **({'suite_hash': compose.fingerprint()} if suite in ('compose','followup') else {}),
                'harness': tt.fingerprint(), 'runner': digest(Path(__file__).read_bytes()),
                'dependencies': inventory['versions'], 'data': inventory['data'],
                'settings': {a:config(a,effort) for a in ARMS}, 'cap': round(len(plan)*tt.COMMON['max_cost_usd'],4)}


def outage(row):
    return any(status in (401,402,403,429,503) or error.endswith('Timeout')
               for _,error,status in row['problems']) or row['status'] == 'exception'


async def trial(folder, case, stage, arm, slots, data, frozen):
    key = f'{case}-{stage}-{arm}'
    out = folder/(key+'.json')
    if out.exists():
        return
    with tempfile.TemporaryDirectory() as tmp, run_context.request_scope(key,'trial'):
        root = Path(tmp)
        p = setup(root,case,stage,data)
        hitl.set_work_mode('auto')
        settings = copy.deepcopy(frozen['settings'][arm])
        model = tt.Model(settings, slots)
        def factory(*args):
            ws = Lab(*args)
            ws.project, ws.stage, ws.data = p, stage, data
            return ws
        engine = CodingHarness(root, model=model, config=settings, workspace_factory=factory, system_prompt=PROMPT)
        query = (p.goal+' Source reference: '+p.reference+'. '
                 + ('Public interface tests in public.py. ' if p.domain != 'math' else '')
                 + 'Create '+p.target+' and run check public. Only that file may change.')
        out.with_suffix('.started').touch(exist_ok=False)
        start = time.monotonic()
        result, error = {}, ''
        try:
            result = await engine.run(query, reasoning=frozen['effort'], session_id='solution')
        except Exception as exc:  # noqa: BLE001 - record failure and stop admitting trials
            error = type(exc).__name__
        elapsed = round(time.monotonic()-start,3)
        source = (root/p.target).read_text() if (root/p.target).is_file() else ''
        usage = model.usage()
        events = [json.loads(s) for s in (engine.workspace.directory/'supervisor.jsonl').read_text().splitlines()]
        trace = [{k:v for k,v in e.items() if k not in ('agent','kind','ts')}
                 for e in events if e['kind']=='swarm-search']
        actions = [(e['text'], e['ok']) for e in events if e['kind']=='action']
        row = {'case': case, 'stage': stage, 'domain': p.domain, 'arm': arm, 'status': result.get('status','exception'),
                   'stop': result.get('completion',{}).get('state',error),
                   'public': 'public' in engine.workspace.passed, 'source': source, 'source_hash': digest(source.encode()),
                   'elapsed': elapsed, 'admissions': model.admissions, 'problems': model.problems, 'peak': model.parallel,
                   'actions': actions, 'trace': trace, 'budget': engine.token_budget.packet(),
                   'usage': {k:usage[k] for k in ('model','tokens_in','tokens_out','tokens','cost','calls',
                       'cached_tokens','cost_estimated','endpoints_used','failed_requests','truncated_outputs',
                       'reasoning_tokens','reasoning_usage_calls')}}
        tt.save(out, row)
        print(key, row['status'], row['stop'], row['public'], usage['tokens'], usage['cost'],
              model.parallel, model.problems, [e['text'] for e in trace], flush=True)
        return row


async def campaign(args):
    folder, data = args.output, args.data
    frozen = protocol(data, args.suite, args.effort)
    print('Trials',len(frozen['plan']), 'cap USD',frozen['cap'], flush=True)
    if not args.live and not args.score:
        return
    folder.mkdir(exist_ok=True, parents=True)
    manifest = folder/'manifest.json'
    if not manifest.exists() and args.live:
        tt.save(manifest, frozen)
    saved = json.loads(manifest.read_text())
    if args.live and saved != json.loads(json.dumps(frozen)):
        raise ValueError('Protocol mismatch')
    if not args.live and (saved['plan'] != json.loads(json.dumps(frozen['plan'])) or
                          saved.get('suite_hash') != frozen.get('suite_hash') or
                          saved['dependencies'] != frozen['dependencies'] or saved['data'] != frozen['data']):
        raise ValueError('Incompatible replay inputs')
    if args.live:
        if args.suite in ('compose','followup') and not (await compose.check())['ok']:
            raise RuntimeError('Prerequisites did not pass kernel replay')
        slots = asyncio.Semaphore(3)
        for item in frozen['plan']:
            row = await trial(folder, *item, slots, data, frozen)
            if row and outage(row):
                raise RuntimeError('Provider or runtime failure. Queue stopped before the next task.')
    if args.score:
        rows = [json.loads((folder/f'{c}-{s}-{a}.json').read_text()) for c,s,a in frozen['plan']]
        scores = []
        for r in rows:
            if digest(r['source'].encode()) != r['source_hash']:
                raise ValueError('Recorded artifact hash mismatch')
            outcome = await grade(r['case'], r['stage'], data, r['source'], False)
            ok = outcome['ok'] and r['public'] and r['status']=='done'
            scores.append({'case': r['case'],'stage': r['stage'],'arm': r['arm'],'domain': r['domain'],
                               'sha256': r['source_hash'],'passed': ok,'artifact': outcome['ok'],
                               'accuracy': outcome.get('scores')})
            print(r['case'],r['arm'],ok,flush=True)
        if not (folder/'scores.json').exists():
            tt.save(folder/'scores.json',scores)
        elif json.loads((folder/'scores.json').read_text()) != scores:
            raise ValueError('Score changed on replay')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--score', action='store_true')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--suite', choices=SUITES, default='projects')
    parser.add_argument('--effort', choices=['low','auto'], default='low')
    asyncio.run(campaign(parser.parse_args()))
