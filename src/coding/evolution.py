"""One bounded self-edit experiment. The live agent never imports candidate code."""
from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import uuid

from .harness import CodingHarness, Turn, Workspace, _atomic
from .orchestration import scoped_schema
from .packing import pack, size

TOOLS = {'tree', 'read', 'edit', 'check', 'evidence'}
RUNNER = """
import json, resource, runpy
resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
resource.setrlimit(resource.RLIMIT_FSIZE, (256000, 256000))
pack = runpy.run_path('packing.py')['pack']
cases = json.load(open('inputs.json'))
before = json.dumps(cases)
results = [pack(p, i+1, 2000) for i,p in enumerate(cases)]
if json.dumps(cases) != before or results != [pack(p, i+1, 2000) for i,p in enumerate(json.loads(before))]:
    raise ValueError('input mutation or inconsistent results')
print(json.dumps(results, ensure_ascii=False))
"""


def cases(holdout):
    """Synthetic inputs only. No project data, user logs or benchmark answers."""
    result = []
    for i, count in enumerate((91, 65, 690, 1450) if holdout else (110, 150, 500, 1200)):
        old = 'λ' * count if holdout else 'x' * count
        rows = [{'tool': 'search', 'ok': True, 'output': old, 'evidence_id': '1'},
                {'tool': 'check', 'ok': False, 'output': 'missing case ' + old[:80], 'evidence_id': '2'},
                {'tool': 'read', 'ok': True, 'output': 'CURRENT', 'evidence_id': '3',
                 'args': {'path': 'current.py'}}]
        packet = {'task': 'Correct the result', 'plan': ['read', 'fix', 'check'],
                  'phase': 'repair', 'human_steering': [{'id': 'u1', 'text': 'Keep the API'}],
                  'active_failure': rows[1], 'verified': False, 'checks': {'unit': ['test']},
                  'obligations': {'requirements': [{'id': 'r1', 'text': 'Keep invariants'}]},
                  'pending_proposals': [{'id': 'p'}], 'human_action': [{'id': 'q'}]}
        scope = packet if i % 2 == 0 else packet.setdefault('working_memory', {'summary': 'unverified'})
        scope['observations' if scope is not packet else 'recent'] = rows
        scope['inspected_content'] = {'earlier.py': old * 2, 'current.py': 'CURRENT'}
        if i == 1:
            packet['task'] += ' constraint' * 180
        if holdout:
            packet.update(human_action=[{'id':'q2', 'question':'Keep the input schema?'}],
                          failed_checks=['unit'], changed=['current.py'], completed_results=[{'evidence_id':'10'}])
            rows.insert(1, {'tool':'edit','output':'permission denied','ok':False,'evidence_id':'4'})
        result.append(packet)
    return result


def score(inputs, outputs):
    """Parent-side allowlist of transformations. Candidate never sets its own score."""
    if not isinstance(outputs, list) or len(inputs) != len(outputs):
        raise ValueError('wrong result count')
    import copy
    for i, (packet, output) in enumerate(zip(inputs, outputs)):
        expected = copy.deepcopy(packet)
        memory = expected.get('working_memory', expected)
        meta = output['continuation']
        if (meta.get('context_id') != i+1 or meta.get('policy') != 'adaptive'
                or set(meta) - {'context_id', 'policy', 'masked_outputs', 'archived_source_paths'}):
            raise ValueError('invalid retrieval pointer')
        if meta.get('archived_source_paths'):
            if meta['archived_source_paths'] != ['earlier.py'] or size(packet) <= 2000:
                raise ValueError('invalid source eviction')
            del memory['inspected_content']['earlier.py']
        if meta.get('masked_outputs'):
            if meta['masked_outputs'] != 1 or size(packet) <= 2000:
                raise ValueError('unexpected observation change')
            memory.get('recent', memory.get('observations'))[0]['output'] = '[archived output, use evidence id]'
        expected['continuation'] = meta
        if json.dumps(expected, sort_keys=True) != json.dumps(output, sort_keys=True):
            raise ValueError('protected content changed')
    return sum(map(size, outputs))


async def evaluate(source, holdout):
    inputs = cases(holdout)
    baseline = score(inputs, [pack(p, i+1, 2000) for i, p in enumerate(inputs)])
    with tempfile.TemporaryDirectory(prefix='sea-probe-') as name:
        root = Path(name).resolve()
        (root/'packing.py').write_text(source)
        (root/'inputs.json').write_text(json.dumps(inputs))
        probe = Workspace(root, root/'.sea', {})
        try:
            run = await probe.command(['/usr/bin/env', '-i', sys.executable, '-I', '-S', '-B', '-c', RUNNER], timeout=8)
        finally:
            probe._scratch.cleanup()
    report = {'baseline_bytes': baseline, 'cases': len(inputs), 'valid': False}
    if not run['ok']:
        report['error'] = 'isolated check failed: ' + run['output'][-350:]
        return report
    try:
        measured = score(inputs, json.loads(run['output']))
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        report['error'] = str(exc)[:180]
        return report
    return dict(report, valid=True, candidate_bytes=measured, saved_bytes=baseline-measured)


class CandidateWorkspace(Workspace):
    async def execute(self, name, args, readonly=False):
        if (name not in TOOLS or name in {'read','edit'} and args.get('path') != 'packing.py'
                or name == 'edit' and ('changes' in args or set(args) != {'path','old','new'})
                or name == 'check' and args != {'name':'packing'}):
            return {'ok': False, 'output': 'Only single-file edits of packing.py and the fixed check are allowed.'}
        return await super().execute(name, args, readonly)

    async def snapshot_check(self, name, network=False):
        report = await evaluate(self.path('packing.py').read_text(), False)
        return {'ok': report['valid'] and report['saved_bytes'] > 0, 'output': json.dumps(report)}


async def evolve(root, goal, config, *, model=None, control=None, reasoning='auto', progress=None):
    from src.runtime import hitl
    from src.security.integrity import require_integrity
    require_integrity()
    if hitl.is_plan() or not goal.strip():
        raise ValueError('evolve requires an explicit goal and edit mode')
    archive = root.resolve()/'.sea'/'evolution'
    if archive.parent.is_symlink() or archive.is_symlink():
        raise ValueError('unsafe evolution archive')
    original = Path(__file__).with_name('packing.py').read_text()
    policy = dict(config, required_checks=['packing'], planning='required', orchestration={'enabled': False},
                  navigation={'backend': 'lexical'}, allow_web=False, learn=False,
                  supervisor_review=False, source_prefetch_bytes=0, checks={'packing': ['fixed-evaluator']},
                  max_turns=min(12, int(config.get('max_turns', 48))), action_protocol='json')
    with tempfile.TemporaryDirectory(prefix='sea-candidate-') as name:
        workspace = Path(name).resolve()
        (workspace/'packing.py').write_text(original)
        agent = CodingHarness(workspace, config=policy, model=model, workspace_factory=CandidateWorkspace,
            turn_schema=scoped_schema(Turn, TOOLS, can_delegate=False, registered_checks=['packing']),
            system_prompt='Propose one small improvement to pack() in packing.py. Plan, read, edit {path,old,new}, '
            'check {name:"packing"}, finish. Preserve public signatures, immutable inputs, active failures, '
            'last observation, all instructions and IDs. Only mask older successes with the same marker or '
            'spill older sources. Keep small packets intact. Reduce bytes on large packets. No other tools or files.')
        result = await agent.run(goal, reasoning=reasoning, control=control, progress=progress)
        candidate = (workspace/'packing.py').read_text()
    changed = candidate != original
    report = {'goal': goal, 'base_sha256': hashlib.sha256(original.encode()).hexdigest(),
              'candidate_sha256': hashlib.sha256(candidate.encode()).hexdigest(),
              'agent_status': result['status'], 'usage': result['token_budget'], 'installed': False,
              'cost_usd': result.get('cost'), 'stop_reason': result['completion']['state']}
    accepted = False
    if changed and result['status'] == 'done' and 'packing' in result['checks_passed']:
        require_integrity()
        report['development'] = await evaluate(candidate, False)
        report['holdout'] = await evaluate(candidate, True)
        accepted = all(report[key].get('saved_bytes', 0) > 0 for key in ('development', 'holdout'))
    report['decision'] = 'review' if accepted else 'reject'
    directory = archive/uuid.uuid4().hex
    directory.mkdir(mode=0o700, parents=True)
    label = 'src/coding/packing.py'
    patch = ''.join(difflib.unified_diff(original.splitlines(True), candidate.splitlines(True),
                                         fromfile='a/'+label, tofile='b/'+label))
    _atomic(directory/'candidate.patch', patch)
    _atomic(directory/'report.json', json.dumps(report, ensure_ascii=False, indent=2))
    message = 'Кандидат прошёл пробы и ждёт ревью.' if accepted else 'Кандидат отклонён.'
    return {'status': 'done' if accepted else 'rejected', 'report': report, 'directory': str(directory),
            'final_answer': f'{message} Ядро без изменений. Отчёт и патч в {directory}'}
