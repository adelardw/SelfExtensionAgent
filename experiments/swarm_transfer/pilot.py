"""Run from repository root with python -m experiments.swarm_transfer.pilot."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import sqlite3

from pydantic import BaseModel

from src.coding.budget import token_scope, worker_scope
from src.coding.control import SessionControl
from src.coding.decision import Branch
from src.coding.harness import CodingHarness, Workspace
from src.coding.model import OpenRouterModel
from src.coding.orchestration import Orchestrator
from src.coding.supervisor import Supervisor
from src.security.integrity import require_integrity
from .cases import CASES, NOISE, check

CONFIG = dict(backend='openrouter', model='qwen/qwen3.5-9b', max_cost_usd=0.025,
              max_input_usd_per_million=0.15, max_output_usd_per_million=0.50,
              max_total_tokens=45000, temperature=0, structured_output='json_object',
              timeout_seconds=45, max_output_tokens=640, provider_retries=0,
              navigation={'backend': 'lexical'})
METRICS = ['calls', 'tokens_in', 'tokens_out', 'cached_tokens', 'cost', 'failed_requests']


class Answer(BaseModel, extra='forbid'):
    text: str


def workspace(root):
    directory = root / '.sea/coding/example'
    directory.mkdir(parents=True)
    return Workspace(root, directory, {})


async def controls():
    examples = {
        'service': ("SELECT m.id, sum(CASE o.kind WHEN 'sale' THEN cents WHEN 'refund' THEN -cents ELSE 0 END) AS amount "
                    "FROM members m JOIN orders o ON o.member_id=m.id WHERE tier='pro' AND day BETWEEN 8 AND 14 "
                    "GROUP BY m.id HAVING amount>0 ORDER BY m.id", 'select 1, 2'),
        'algorithm': ('def windows(xs,n):\n return [i+1 for i in range(len(xs)-n+1) if n>0 and '
                      'sum(xs[i:i+n])>0 and sum(x<0 for x in xs[i:i+n])==1]', 'def windows(xs,n):\n return []'),
        'proof': ('omega', 'rfl'),
    }
    for case, pair in examples.items():
        with TemporaryDirectory() as tmp:
            ws = workspace(Path(tmp))
            for sample, expected in zip(pair, (True, False)):
                if await check(ws, case, sample) != expected:
                    raise RuntimeError(f'Control failed: {case}, expected {expected}')
    print('Positive and negative controls passed.', flush=True)


def delta(model, start):
    current = model.usage()
    return {k: round(current[k] - start[k], 9) for k in METRICS}


async def trial(name, root, index):
    ws, model = workspace(root), OpenRouterModel(CONFIG)
    if model.base != 'https://openrouter.ai/api/v1':
        raise ValueError('Pilot requires the official endpoint')
    harness = CodingHarness(root, model=model, config=CONFIG)
    harness.control = SessionControl()
    sup = Supervisor(ws.directory, harness.control, model, False)
    harness.control.supervisor = sup
    o = Orchestrator(harness, ws, sup, dict(critic={'enabled': False}, decision={'max_calls': 0},
                                          cloud_slots=2, observer=True, max_nodes=8, max_depth=3))
    sched = o.scheduler
    goal, docs, grammar = CASES[name]
    sources = [NOISE[0], docs[0], NOISE[1], docs[1], NOISE[2]]
    for i, text in enumerate(sources):
        ws.path(f'ref{i}.txt').write_text(text)
    main = sched.nodes['main']
    main.task = goal
    outcome = {'case': name, 'arms': {}}

    async def ask(actor, system, data):
        messages = [{'role': 'system', 'content': system},
                    {'role': 'user', 'content': json.dumps(data, ensure_ascii=False)}]
        with worker_scope(0, actor):
            result = await sched.call(actor, lambda: model(messages, Answer, 'low'))
        return result.text.strip()

    async def solve(actor, arm, context):
        start, t = model.usage(), time.monotonic()
        row = outcome['arms'][arm] = {}
        try:
            code = await ask(actor, 'Use the supplied data to solve the task. Return the artifact in text, no fences. '+grammar,
                             {'task': goal, **context})
            row['receipt'] = sup.agents[actor.id]['receipt'].get('peer_findings', [])
            row['answer'] = code
            try:
                row['passed'] = await check(ws, name, code)
            except (ValueError, SyntaxError, OverflowError, sqlite3.Error):
                row['passed'] = False
        except Exception as exc:
            row['error'] = type(exc).__name__
        finally:
            row.update(delta(model, start), seconds=round(time.monotonic()-t, 3))

    async def team():
        start, t = model.usage(), time.monotonic()
        research = sched.create('main', Branch(mode='plan', task='Assemble source constraints', tools=[]))
        build = sched.create('main', Branch(mode='plan', task='Integrate a candidate', tools=[]))
        actor = sched.create(build.id, Branch(mode='reason', task=goal, tools=[]))
        consumer = o.workspace(actor)
        follow = await consumer.execute('context', {'action': 'follow', 'root': research.id}, readonly=True)
        if not follow['ok']:
            raise RuntimeError('Subscription failed')

        async def extract(node):
            reader = o.workspace(node)
            data = await reader.execute('read', {'path': node.task}, readonly=True)
            if not data['ok']:
                raise RuntimeError('Read failed')
            eid = ws.record(data)
            sup.action(node.id, 'read', True, eid)
            summary = await ask(node, 'Extract every precise constraint relevant to the task from this source in at most '
                                '210 characters. Preserve identifiers, units, signs and boundaries. Do not solve.',
                                {'task': goal, 'source': data['output']})
            result = await reader.execute('share', {'text': summary, 'files': [node.task],
                                                    'evidence': [eid], 'trigger': 'contract'}, readonly=True)
            if not result['ok']:
                raise RuntimeError('Publication failed')
            sup.action(node.id, 'share', True, ws.record(result))
            return summary

        branches = [Branch(mode='research', task=f'ref{i}.txt', tools=[]) for i in (1, 3)]
        reports = await sched.group(research.id, branches, extract)
        outcome['preparation'] = {**delta(model, start), 'seconds': round(time.monotonic()-t, 3)}
        if not all(row['status'] == 'done' for row in reports):
            raise RuntimeError('Missing source report')
        # Both swarm arms use the very same extractions. Charge preparation to both.
        await consumer.navigator.select(actor.task)
        routed = o.cooperation(actor, consumer)['recent_findings']
        outcome['reports'] = [r['result'] for r in reports]
        outcome['routed_ids'] = [r['id'] for r in routed]
        for arm in (['full', 'selective'] if index % 2 == 0 else ['selective', 'full']):
            data = ({'sources': sources, 'notes': outcome['reports']} if arm == 'full'
                    else {'cooperation': {'recent_findings': routed}})
            await solve(actor, arm, data)

    initial = model.usage()
    try:
        if index % 2 == 0:
            await solve(main, 'single', {'sources': sources})
        await team()
        if index % 2:
            await solve(main, 'single', {'sources': sources})
    except Exception as exc:
        outcome['error'] = type(exc).__name__
    finally:
        outcome['physical'] = delta(model, initial)
        outcome['estimated_cost'] = model.usage()['cost_estimated']
        await o.close()
    return outcome


def digest():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))}


async def run(output):
    require_integrity()
    await controls()
    if not output:
        return
    with Path(output).open('x') as out:
        print(json.dumps({'model': CONFIG['model'], 'files': digest()}), file=out, flush=True)
        for index, name in enumerate(CASES):
            with TemporaryDirectory() as tmp, token_scope(CONFIG['max_total_tokens']):
                record = await asyncio.wait_for(trial(name, Path(tmp), index), 300)
            print(json.dumps(record, ensure_ascii=False), file=out, flush=True)
            print(name, record.get('error'), {k: r.get('passed', r.get('error')) for k, r in record['arms'].items()},
                  record['physical'], flush=True)
            if not record['physical']['calls'] or record['physical']['failed_requests']:
                break


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cloud-output', help='Opt in to OpenRouter calls and write a NEW JSONL')
    asyncio.run(run(parser.parse_args().cloud_output))
