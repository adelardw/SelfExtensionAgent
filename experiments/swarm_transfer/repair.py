"""Diagnostic only. Repair frozen failures using public examples, then score independently."""
import argparse
import asyncio
import json
from pathlib import Path
import time
from tempfile import TemporaryDirectory

from src.coding.harness import CodingHarness, Workspace
from src.coding.model import OpenRouterModel
from src.runtime import hitl, run_context
from src.security.integrity import require_integrity
from .pilot import CONFIG, METRICS, workspace
from .transfer import selected, grade

BASE = Path(__file__).parent
FILES = {'solution.py', 'requirements.md', 'test.py'}


class Lab(Workspace):
    """Only solution.py may change. The environment never contains the hidden evaluator."""
    async def overview(self):
        return {'paths': sorted(FILES)}

    async def execute(self, name, args, readonly=False):
        if (name not in {'read', 'search', 'tree', 'context', 'share', 'evidence', 'edit', 'check'}
                or name == 'edit' and (args.get('path') != 'solution.py' or 'changes' in args)
                or name == 'check' and (args != {'name': 'public'})
                or name == 'read' and args.get('path') not in FILES):
            return {'ok': False, 'output': 'Lab permits reads, context, share, edit solution.py and check public.'}
        result = await super().execute(name, args, readonly)
        if name == 'check':
            result['output'] = result['output'].replace(str(Path.home()), '<home>')
        return result


class Cloud(OpenRouterModel):
    async def __call__(self, messages, schema, effort):
        if str(Path.home()) in json.dumps(messages):
            raise RuntimeError('Unexpected local path in experiment packet')
        return await super().__call__(messages, schema, effort)


async def repair(case, source, root, live, focused=False):
    config = {**CONFIG, 'structured_output': 'auto', 'max_cost_usd': .04, 'max_turns': 10,
              'max_output_tokens': 1200, 'max_wall_seconds': 180, 'max_total_tokens': 120000, 'cloud_context_tokens': 32768,
              'trajectory_logging': False, 'allow_web': False, 'learn': False, 'planning': 'adaptive',
              'context_policy': 'adaptive', 'adaptive_tools': True, 'supervisor_review': False,
              'checks': {'public': ['python3', '-I', '-B', 'test.py']}, 'required_checks': ['public'],
              'orchestration': {'enabled': True, 'max_nodes': 5, 'max_depth': 2, 'observer': True, 'focused_repair': focused,
                                'critic': {'enabled': False}, 'decision': {'max_calls': 0}}}
    model = Cloud(config)
    if model.base != 'https://openrouter.ai/api/v1':
        raise ValueError('Pilot requires the official endpoint')
    (root/'solution.py').write_text(source)
    (root/'requirements.md').write_text(case['spec'])
    (root/'test.py').write_text("exec(open('solution.py').read())\nexamples = "+repr(case['public'])+
                               "\nfor ex in examples:\n    value = solve(ex['input'])\n"
                               "    if value != ex['output']:\n        print('expected', ex['output'], 'got', value)\n"
                               "        raise SystemExit(1)\nprint('public checks passed')\n")
    lab = workspace(root)
    result = await lab.snapshot_check('public') if 'public' in lab.checks else await lab.command(config['checks']['public'])
    if result['ok'] or 'expected' not in result['output']:
        raise RuntimeError('The public examples must demonstrate a behavioral failure')
    if not live:
        print(case['id'], 'public example reproduces failure')
        return
    query = ('Repair solve(data) in solution.py to satisfy requirements.md. Start by running check public. '
             'Inspect the source, make a minimal edit and run check public again. '
             'Keep the API and assertions. You may use only read, tree, search, context, share, evidence, edit and check.')
    engine = CodingHarness(root, model=model, workspace_factory=Lab, config=config)
    start = time.monotonic()
    with run_context.request_scope('diagnostic', 'coding-eval'):
        hitl.set_work_mode('auto')
        result = await engine.run(query, reasoning='low')
    answer = (root/'solution.py').read_text()
    with TemporaryDirectory() as test:
        outcome = await grade(workspace(Path(test)), answer, case['checks'])
    usage = model.usage()
    return {'case': case['id'], 'status': result['status'],
            'focused_attempts': sum(e['kind']=='focused-repair' for e in engine.supervisor.events), 'completion': result['completion']['state'],
            'actions': [row['tool'] for row in engine.supervisor.agents['main']['actions']],
            'answer': answer, 'grade': outcome, 'seconds': round(time.monotonic()-start, 3),
            'usage': {k: usage[k] for k in METRICS + ['cost_estimated']}}


async def main(filename, focused):
    require_integrity()
    rows = list(map(json.loads, (BASE/'transfer.jsonl').read_text().splitlines()))[1:]
    tasks = {case['id']: case for case in selected()}
    out = Path(filename).open('x') if filename else None
    try:
        for record in rows:
            arm = record['arms']['span']
            if arm.get('grade') != 'wrong':
                continue
            with TemporaryDirectory() as tmp:
                result = await repair(tasks[record['id']], arm['answer'], Path(tmp), bool(out), focused)
            if out:
                print(json.dumps(result), file=out, flush=True)
                print({k:v for k,v in result.items() if k != 'answer'})
    finally:
        if out:
            out.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cloud-output', help='Opt into one live repair run per wrong executable answer')
    parser.add_argument('--focused', action='store_true')
    args = parser.parse_args()
    asyncio.run(main(args.cloud_output, args.focused))
