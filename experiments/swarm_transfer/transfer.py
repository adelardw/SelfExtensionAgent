"""Paired delivery of an intact specification. Routing uses no model calls."""
import argparse
import ast
import asyncio
import hashlib
import json
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory

from experiments.campaign600.cases import SPECS, build
from src.coding.budget import token_scope, worker_scope
from src.coding.control import SessionControl
from src.coding.decision import Branch
from src.coding.harness import CodingHarness
from src.coding.model import OpenRouterModel
from src.coding.orchestration import Orchestrator
from src.coding.supervisor import Supervisor
from src.security.integrity import require_integrity
from .cases import verdict
from .pilot import Answer, CONFIG, delta, workspace

TASK = ('Implement solve(data) for module {family}. Return the described JSON-compatible value. '
        'The argument data is the input object. Output plain Python code in text, without markdown or I/O. '
        'Only imports from collections, heapq, math, functools, itertools are supported.')
LIBRARIES = {'collections', 'heapq', 'math', 'functools', 'itertools'}


async def grade(ws, code, tests):
    if len(code) > 4000:
        return 'format'
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 'syntax'
    if not any(isinstance(n, ast.FunctionDef) and n.name == 'solve' for n in tree.body):
        return 'format'
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and (n.module not in LIBRARIES or n.level):
            return 'imports'
        if isinstance(n, ast.Import) and any(a.name not in LIBRARIES for a in n.names):
            return 'imports'
        if isinstance(n, ast.Attribute) and n.attr.startswith('_'):
            return 'syntax_policy'
        if isinstance(n, ast.Name) and (n.id.startswith('__') or n.id in
                                        {'open', 'exec', 'eval', 'compile', 'globals', 'locals', 'getattr', 'setattr'}):
            return 'syntax_policy'
    # Syntax filtering is an extra restriction. The harness sandbox is mandatory.
    inputs = [r['input'] for r in tests]
    ws.path('candidate.py').write_text('import resource\nresource.setrlimit(resource.RLIMIT_CPU, (2,2))\n'
                                        'resource.setrlimit(resource.RLIMIT_FSIZE, (65536,65536))\n'
                                        + code + '\nimport json\nprint(json.dumps([solve(v) for v in '
                                        + repr(inputs) + '],allow_nan=False))\n')
    result = await ws.command([sys.executable, '-I', '-S', 'candidate.py'], timeout=5)
    if not verdict(result):
        return 'execution'
    try:
        actual = json.loads(result['output'])
    except (ValueError, RecursionError):
        return 'invalid_output'
    expected = [r['output'] for r in tests]
    return 'pass' if json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True) else 'wrong'


async def route(o, family, task):
    scheduler = o.scheduler
    planner = scheduler.create('main', Branch(mode='plan', task='Locate current requirements', tools=[]))
    integrator = scheduler.create('main', Branch(mode='plan', task='Build', tools=[]))
    solver = scheduler.create(integrator.id, Branch(mode='implement', task=task, tools=[]))
    view = o.workspace(solver)
    sub = await view.execute('context', {'action': 'follow', 'root': planner.id}, readonly=True)
    if not sub['ok']:
        raise RuntimeError('No subscription')

    async def lookup(n):
        ws = o.workspace(n)
        result = await ws.execute('context', {'action': 'locate', 'query': family}, readonly=True)
        o.supervisor.action(n.id, 'context', result['ok'], o.ws.record(result))
        hit = json.loads(result['output'])['hits'][0]
        shared = await ws.execute('share', {k: hit[k] for k in ('path', 'start', 'end')}, readonly=True)
        o.supervisor.action(n.id, 'share', shared['ok'], o.ws.record(shared))
        if not shared['ok']:
            raise RuntimeError('No source')
        return json.loads(shared['output'])['id']

    reports = await scheduler.group(planner.id, [Branch(mode='research', task=family, tools=[])], lookup)
    if reports[0]['status'] != 'done':
        raise RuntimeError('Missing source')
    await view.navigator.select(task)
    findings = o.cooperation(solver, view)['recent_findings']
    for item in findings:
        if item.get('archived'):
            result = await view.execute('context', {'action': 'open', 'id': item['id']}, readonly=True)
            if not result['ok']:
                raise RuntimeError('Invalid source')
            item.update(json.loads(result['output']))
            item.pop('archived', None)
    return solver, findings


def selected():
    return [r for r in build() if r['kind'] == 'code' and r['variant'] == 0][:6]


async def one(case, index, root, cloud):
    family = case['family']
    task = TASK.format(family=family)
    model = OpenRouterModel(CONFIG)
    if model.base != 'https://openrouter.ai/api/v1':
        raise ValueError('Pilot requires the official endpoint')
    harness = CodingHarness(root, model=model, config=CONFIG)
    harness.control = SessionControl()
    ws = workspace(root)
    catalog = [f'{key}: {value}' for key, value in SPECS.items()]
    ws.path('contracts.txt').write_text('\n'.join(catalog))
    sup = Supervisor(ws.directory, harness.control, model, False)
    harness.control.supervisor = sup
    o = Orchestrator(harness, ws, sup, dict(critic={'enabled': False}, decision={'max_calls': 0},
                                          cloud_slots=2, observer=True, max_nodes=8, max_depth=3))
    row = {'id': case['id'], 'arms': {}}
    try:
        for arm in (['catalog', 'span'] if index % 2 == 0 else ['span', 'catalog']):
            start, t = model.usage(), time.monotonic()
            packet = {'task': task, 'examples': case['public']}
            if arm == 'span':
                actor, findings = await route(o, family, task)
                row['exact'] = [r.get('text') for r in findings] == [f'{family}: {case["spec"]}']
                packet['cooperation'] = {'recent_findings': findings}
            else:
                actor = o.scheduler.nodes['main']
                packet['catalog'] = catalog
            if not cloud:
                continue
            messages = [{'role': 'system', 'content': 'Implement the selected contract. Reply with JSON.'},
                        {'role': 'user', 'content': json.dumps(packet, ensure_ascii=False)}]
            attempt = row['arms'][arm] = {}
            try:
                with worker_scope(0, actor):
                    result = await o.scheduler.call(actor, lambda: model(messages, Answer, 'low'))
                attempt['answer'] = result.text
                attempt['received'] = sup.agents[actor.id]['receipt'].get('peer_findings', [])
                # Grading never writes candidates or evaluator inputs into the retrieval corpus.
                with TemporaryDirectory() as grading_dir:
                    attempt['grade'] = await grade(workspace(Path(grading_dir)), result.text, case['checks'])
            except (ValueError, OSError) as exc:
                attempt['error'] = type(exc).__name__
            attempt.update(delta(model, start), seconds=round(time.monotonic()-t, 3))
            if attempt['failed_requests']:
                break
        row['estimated_cost'] = model.usage()['cost_estimated']
        return row
    finally:
        await o.close()


async def run(output):
    require_integrity()
    if not output:
        with TemporaryDirectory() as tmp:
            ws = workspace(Path(tmp))
            control = [{'input': [1], 'output': [1]}]
            if (await grade(ws, 'def solve(data): return data', control) != 'pass' or
                    await grade(ws, 'def solve(data): return []', control) != 'wrong'):
                raise RuntimeError('Calibration failed')
    out = Path(output).open('x') if output else None
    try:
        if out:
            print(json.dumps({'model': CONFIG['model'], 'sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}),
                  file=out, flush=True)
        for i, case in enumerate(selected()):
            with TemporaryDirectory() as tmp, token_scope(CONFIG['max_total_tokens']):
                record = await asyncio.wait_for(one(case, i, Path(tmp), bool(out)), 180)
            print(record['id'], record['exact'], {k: v.get('grade', v.get('error')) for k, v in record['arms'].items()},
                  flush=True)
            if out:
                print(json.dumps(record, ensure_ascii=False), file=out, flush=True)
            if any(r['failed_requests'] for r in record['arms'].values()):
                break
    finally:
        if out:
            out.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cloud-output', help='Opt in to two calls per case, new JSONL only')
    asyncio.run(run(parser.parse_args().cloud_output))
