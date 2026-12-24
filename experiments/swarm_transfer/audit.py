"""Replay candidate selection and hidden grading with no provider and no fresh sampling."""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from src.coding.control import SessionControl
from src.coding.harness import CodingHarness
from src.coding.orchestration import Orchestrator
from src.coding.supervisor import Supervisor
from src.security.integrity import require_integrity
from .independent import BASE, STRATEGIES, TASK, evaluate
from .pilot import METRICS, workspace
from .transfer import selected, route


def verify_hashes():
    for name in ('plan', 'transfer', 'independent', 'repair', 'records'):
        for entry in (BASE / (name + '.sha256')).read_text().splitlines():
            digest, rel = entry.split('  ', 1)
            if hashlib.sha256((BASE/rel).read_bytes()).hexdigest() != digest:
                raise ValueError(f'File changed: {rel}')


def records(file):
    return [json.loads(row) for row in (BASE/file).read_text().splitlines()]


async def replay(case, arm, frozen, restart, root):
    if case['id'] != frozen['id'] or case['id'] != restart['id']:
        raise ValueError('Mismatched tasks')
    model = SimpleNamespace()
    harness = CodingHarness(root, model=model, config={'backend': 'openrouter', 'navigation': {'backend': 'lexical'}})
    harness.control = SessionControl()
    ws = workspace(root)
    sup = Supervisor(ws.directory, harness.control, model, False)
    harness.control.supervisor = sup
    engine = Orchestrator(harness, ws, sup, dict(critic={'enabled': False}, decision={'max_calls': 0},
                                                cloud_slots=1, max_nodes=8))
    initial = frozen['arms'][arm]
    try:
        if arm == 'span':
            from .transfer import SPECS
            ws.path('contracts.txt').write_text('\n'.join(f'{k}: {v}' for k, v in SPECS.items()))
            actor, findings = await route(engine, case['family'], TASK.format(family=case['family']))
            if not frozen['exact'] or [r.get('text') for r in findings] != [f"{case['family']}: {case['spec']}"]:
                raise ValueError('Incorrect source transfer')
            if 'answer' in initial and initial.get('received') != [r['id'] for r in findings]:
                raise ValueError('Mismatched receipt')
        if 'answer' in initial and await evaluate(initial['answer'], case['checks']) != initial['grade']:
            raise ValueError('First grade mismatch')
        attempts = iter(restart['attempts'])
        public = case['public']

        async def propose(mode, instruction, task):
            a = next(attempts)
            if a['mode'] != mode:
                raise ValueError('Strategy mismatch')
            return a.get('answer')

        async def check(candidate):
            return 'pass' if await evaluate(candidate, public) == 'pass' else 'reject'

        result = await engine.verified_candidates(TASK.format(family=case['family']), initial.get('answer'),
                                                  STRATEGIES, propose, check)
        if next(attempts, None) is not None or result.answer is None or result.attempts[-1][0] != restart.get('kept'):
            raise ValueError('Candidate selection changed')
        grade = await evaluate(result.answer, case['checks'])
        if grade != restart.get('grade'):
            raise ValueError('Held-out grade changed')
        return grade
    finally:
        await engine.close()


async def run():
    require_integrity()
    verify_hashes()
    original = records('transfer.jsonl')[1:]
    summary = {}
    for arm, file in [('catalog', 'catalog.jsonl'), ('span','independent.jsonl')]:
        decisions = records(file)
        total = [r['arms'][arm] for r in original]
        first = sum(row.get('grade') == 'pass' for row in total)
        passed = 0
        for case, frozen, restart in zip(selected(), original, decisions, strict=True):
            with TemporaryDirectory() as tmp:
                result = await replay(case, arm, frozen, restart, Path(tmp))
            total.extend(restart['attempts'])
            passed += result == 'pass'
        usage = {k: round(sum(row[k] for row in total), 9) for k in METRICS}
        summary[arm] = dict(first=first, final=passed, usage=usage, uncached=usage['tokens_in']-usage['cached_tokens'])
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    asyncio.run(run())
