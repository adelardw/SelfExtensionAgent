"""Independent restart selected only by public feedback. No changes to the first study."""
import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from src.coding.budget import token_scope, worker_scope
from src.coding.control import SessionControl
from src.coding.decision import Branch
from src.coding.harness import CodingHarness
from src.coding.model import OpenRouterModel
from src.coding.orchestration import Orchestrator
from src.coding.supervisor import Supervisor
from src.security.integrity import require_integrity
from .pilot import Answer, CONFIG, delta, workspace
from .transfer import TASK, grade, selected

BASE = Path(__file__).parent
STRATEGIES = (
    ('reason', 'Derive the specification directly. Use one simple function. Identify the invariant '
               'and all required outputs before coding. Return only the implementation in text.'),
    ('implement', 'Choose a simple direct implementation using standard library collections. '
                   'Trace both examples mentally, then return only the implementation in text.'),
)


async def evaluate(code, tests):
    if not code:
        return 'no_candidate'
    with TemporaryDirectory() as tmp:
        return await grade(workspace(Path(tmp)), code, tests)


async def replay(case, initial, live):
    start = time.monotonic()
    candidate = initial.get('answer')
    row = {'id': case['id'], 'attempts': [], 'public': await evaluate(candidate, case['public'])}
    if row['public'] == 'pass':
        row['kept'] = 'initial'
    elif live:
        with TemporaryDirectory() as tmp, token_scope(CONFIG['max_total_tokens']):
            root = Path(tmp)
            model = OpenRouterModel(CONFIG)
            if model.base != 'https://openrouter.ai/api/v1':
                raise ValueError('Pilot requires the official endpoint')
            ws = workspace(root)
            harness = CodingHarness(root, model=model, config=CONFIG)
            harness.control = SessionControl()
            sup = Supervisor(ws.directory, harness.control, model, False)
            harness.control.supervisor = sup
            o = Orchestrator(harness, ws, sup, dict(critic={'enabled': False}, decision={'max_calls': 0},
                                                  cloud_slots=1, max_nodes=3))
            try:
                for mode, prompt in STRATEGIES:
                    task = TASK.format(family=case['family'])
                    worker = o.scheduler.create('main', Branch(mode=mode, context='isolated', task=task, tools=[]))
                    packet = {'task': task, 'examples': case['public'], 'specification': case['spec']}
                    messages = [{'role': 'system', 'content': prompt},
                                {'role': 'user', 'content': json.dumps(packet, ensure_ascii=False)}]
                    attempt = {'mode': mode}
                    before = model.usage()
                    try:
                        with worker_scope(0, worker):
                            answer = await o.scheduler.call(worker, lambda: model(messages, Answer, 'low'))
                        attempt['answer'] = answer.text
                        attempt['public'] = await evaluate(answer.text, case['public'])
                    except (ValueError, OSError) as exc:
                        attempt['error'] = type(exc).__name__
                    attempt.update(delta(model, before))
                    row['attempts'].append(attempt)
                    if attempt.get('public') == 'pass':
                        candidate = attempt['answer']
                        row['kept'] = mode
                        break
                    if attempt['failed_requests']:
                        break
                row['estimated_cost'] = model.usage()['cost_estimated']
            finally:
                await o.close()
    # Candidate is frozen before looking at any private grade.
    if 'kept' in row:
        row['grade'] = await evaluate(candidate, case['checks'])
    row['seconds'] = round(time.monotonic()-start, 3)
    return row


async def run(output, arm):
    require_integrity()
    initial = list(map(json.loads, (BASE/'transfer.jsonl').read_text().splitlines()))[1:]
    out = Path(output).open('x') if output else None
    try:
        for case, previous in zip(selected(), initial, strict=True):
            if case['id'] != previous['id']:
                raise ValueError('Mismatched tasks')
            row = await asyncio.wait_for(replay(case, previous['arms'][arm], bool(out)), 150)
            print(row['id'], row['public'], row.get('kept'), row.get('grade'), flush=True)
            if out:
                print(json.dumps(row), file=out, flush=True)
            if any(a['failed_requests'] for a in row['attempts']):
                break
    finally:
        if out:
            out.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cloud-output', help='Opt into up to two isolated continuations per failed public check')
    parser.add_argument('--arm', choices=['catalog', 'span'], default='span')
    args = parser.parse_args()
    asyncio.run(run(args.cloud_output, args.arm))
