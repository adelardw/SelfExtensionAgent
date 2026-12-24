"""Operational coverage for public branch discovery, transport, isolation and expiry."""
import asyncio
import json
from pathlib import Path

import pytest

from src.coding.decision import Branch
from src.coding.harness import CodingHarness, Turn
from src.coding.minds import MindScheduler
from src.coding.request import fit_messages
from src.coding.swarm import ranked
from test_parallel_minds import setup


def child(o, task, parent='main', **kwargs):
    return o.scheduler.create(parent, Branch(task=task, mode='research', tools=kwargs.pop('tools', []), **kwargs))


def call(ws, action, **args):
    result = asyncio.run(ws.execute('context', dict(action=action, **args), readonly=True))
    assert result['ok'], result
    return json.loads(result['output'])


def test_horizontal_subscription_and_revalidation(tmp_path):
    o = setup(tmp_path, observer=True)
    spec = tmp_path / 'requirements.md'
    spec.write_text('background\nOnly signed exports\nmore\n')
    a, b = child(o, 'specifications'), child(o, 'build')
    publisher = child(o, 'collect', a.id)
    consumer = child(o, 'codec', b.id)
    source, dest = o.workspace(publisher), o.workspace(consumer)
    hit = call(source, 'locate', query='signed exports')['hits'][0]
    assert hit == dict(path='requirements.md', start=2, end=2, preview='Only signed exports')
    result = asyncio.run(source.execute('share', dict(path='requirements.md', start=2, end=2), readonly=True))
    report = json.loads(result['output'])
    assert not o.cooperation(consumer, dest)['recent_findings']
    assert call(dest, 'follow', root=a.id)['following'] == [a.id]
    assert call(dest, 'find', query='signed', root=b.id)['findings'] == []
    selected = call(dest, 'find', query='signed', root=a.id)['findings']
    assert selected[0]['author'] == publisher.id
    assert selected[0]['text'] == 'Only signed exports'
    o.scheduler.switch(consumer.id, 'reason')
    assert o.cooperation(consumer, dest)['recent_findings'] == selected
    assert call(dest, 'open', id=report['id'])['span']['start'] == 2
    restored = MindScheduler(o.control, o.supervisor, {'resume': True}, o.ws)
    assert restored.nodes[consumer.id].following == [a.id]
    assert call(dest, 'unfollow', root=a.id)['following'] == []
    assert not o.cooperation(consumer, dest)['recent_findings']
    call(dest, 'follow', root=a.id)
    spec.write_text('background\nNo exports\n')
    assert not call(dest, 'find', query='signed')['findings']
    assert not o.cooperation(consumer, dest)['recent_findings']
    spec.write_text('background\nOnly signed exports\nmore\n')
    (o.ws.directory / f"{report['evidence'][0]}.json").write_text('{}')
    assert not asyncio.run(dest.execute('context', {'action': 'open', 'id': report['id']}))['ok']
    assert not o.cooperation(consumer, dest)['recent_findings']


def test_subtree_observer_without_router_calls(tmp_path):
    o = setup(tmp_path, observer=True, max_nodes=20)
    p = child(o, 'collector')
    blind = child(o, 'NEVER_ROUTE', p.id, context='isolated')
    nested = child(o, 'NEVER_ROUTE', blind.id)
    job = child(o, 'build', p.id)
    job.status, job.tokens = 'running', 30
    job.memory.observations.append({'output': 'PRIVATE'})
    for _ in range(2):
        o.supervisor.action(job.id, 'search', False, '2', 'PRIVATE')
    view = call(o.ws, 'swarm', root=p.id)
    assert view['alerts'] == {job.id: 'two_failures'} and view['actor_tokens'] == 30
    assert view['size'] == 2
    assert o.subtask_ledger()['items'][0]['swarm']['alerts'] == view['alerts']
    assert 'PRIVATE' not in str(view) and 'NEVER_ROUTE' not in str(view)
    for n in (blind, nested):
        for action in ('swarm', 'find', 'open', 'follow', 'unfollow'):
            assert not asyncio.run(o.workspace(n).execute('context', {'action': action, 'root': 'main'}))['ok']
            assert not asyncio.run(o.ws.execute('context', {'action': action, 'root': n.id}))['ok']
    for i in range(5):
        child(o, f'item {i}')
    assert len(call(o.ws, 'swarm', after=call(o.ws, 'swarm')['next'])['actors']) == 2
    assert o.router.calls == 0
    job.status = 'done'
    assert not call(o.ws, 'swarm')['alerts']


def test_span_is_atomic_and_authority_is_unchanged(tmp_path):
    o = setup(tmp_path)
    (tmp_path / 'contract.txt').write_text('q' * 255 + '\nend\n')
    (tmp_path / '.env').write_text('HIDDEN=sentinel')
    source = o.workspace(child(o, 'read'))
    denied = o.workspace(child(o, 'summary only', tools=['context', 'share']))
    args = dict(path='contract.txt', start=1, end=1)
    for row in (dict(args, start=0), dict(args, end=999), dict(args, text='replace'),
                dict(args, path='.env'), dict(args, path='../other')):
        assert not asyncio.run(source.execute('share', row))['ok']
    assert not asyncio.run(denied.execute('share', args))['ok']
    assert not asyncio.run(denied.execute('context', dict(action='locate', query='contract')))['ok']
    assert not call(source, 'locate', query='sentinel')['hits']
    result = asyncio.run(source.execute('share', args))
    item = json.loads(result['output'])
    assert not source.board.valid({**item, 'text': 'fabricated'}, source)
    found = call(o.ws, 'find', query='contract')['findings'][0]
    assert found['archived'] and 'text' not in found
    assert call(o.ws, 'open', id=found['id'])['text'] == 'q' * 255
    assert call(source, 'query', query='contract')['selected_context']


def test_cooperative_coverage_prefers_uncommon_hits_then_uncovered_topics():
    rows = [({'text': text, 'files': {}}, ()) for text in ['x', 'x', 'x y', 'z']]
    assert [r['text'] for r in ranked(rows, {'x','y','z'})] == ['x y', 'z', 'x', 'x']


def test_live_worker_discards_answer_if_other_branch_source_changed(tmp_path):
    spec = tmp_path / 'current.txt'
    spec.write_text('must be sorted')
    packets = []

    class Model:
        async def __call__(self, messages, schema, effort):
            data = json.loads(messages[-1]['content'])
            packets.append(data)
            if len(packets) == 1:
                spec.write_text('new requirement')
                return schema.model_validate({'action': 'finish', 'summary': 'wrong version'})
            return schema.model_validate({'action': 'finish', 'summary': 'fresh'})

    async def run():
        o = setup(tmp_path, Model())
        team = child(o, 'document')
        writer = o.workspace(child(o, 'extract', team.id))
        reader = child(o, 'implement', child(o, 'build').id)
        await o.workspace(reader).execute('context', {'action':'follow', 'root':team.id})
        assert (await writer.execute('share', {'path': 'current.txt', 'start': 1, 'end': 1}))['ok']
        await o.run_mind(reader)
        assert reader.memory.summary == 'fresh'
        assert len(packets) == 2 and not packets[-1]['cooperation']['recent_findings']
        assert 'must be sorted' not in str(packets[-1])
        _, receipt = fit_messages([{'role':'user','content':json.dumps(packets[0])}], Turn, 32768, 512)
        assert receipt['peer_findings']
    asyncio.run(run())


def test_wall_deadline_survives_checkpoint_without_new_call(tmp_path):
    class Model:
        calls = 0

        async def __call__(self, messages, schema, effort):
            self.calls += 1
            return schema.model_validate({'action': 'plan', 'plan': ['read']})

    model = Model()
    config = {'max_wall_seconds': 600, 'max_turns': 1, 'checks': {}, 'trajectory_logging':False}
    result = asyncio.run(CodingHarness(tmp_path, model=model, config=config).run('implement a feature'))
    path = Path(result['completion']['checkpoint'])
    checkpoint = json.loads(path.read_text())
    assert checkpoint['deadline_at'] == result['completion']['deadline_at']
    checkpoint['deadline_at'] = 1
    path.write_text(json.dumps(checkpoint))
    result = asyncio.run(CodingHarness(tmp_path, model=model, config=config).run('implement a feature', resume=True))
    assert model.calls == 1 and result['completion']['state'] == 'deadline'
    assert result['status'] == 'paused' and result['completion']['deadline_at'] == 1
    o = setup(tmp_path)
    with pytest.raises(ValueError):
        o.control.set_deadline(-1)
    o.control.set_deadline(10, 1)
    assert not o.delegation_ready(o.scheduler.nodes['main'])


def test_domains_share_independent_candidate_selection(tmp_path):
    async def run():
        o = setup(tmp_path, max_nodes=5)
        received = []
        strategies = [('reason', 'derive'), ('implement', 'construct')]

        async def propose(mode, instruction, task):
            received.append((mode, instruction, task))
            node = list(o.scheduler.nodes.values())[-1]
            assert node.context == 'isolated' and not node.memory.evidence
            assert not o.cooperation(node, o.workspace(node))
            return mode

        async def verify(candidate):
            return 'pass' if candidate == 'reason' else 'reject'

        result = await o.verified_candidates('solve', 'incorrect', strategies, propose, verify)
        assert result.answer == 'reason' and result.attempts == (('initial','reject'), ('reason','pass'))
        assert received == [('reason', 'derive', 'solve')]
        assert (await o.verified_candidates('solve', 'reason', strategies, propose, verify)).answer == 'reason'
        assert (await o.verified_candidates('solve', None, strategies, propose, verify, retries=0)).answer is None
        assert len(received) == 1

        async def steer(candidate):
            o.control.post('changed goal')
            return 'pass'

        changed = await o.verified_candidates('solve', 'reason', strategies, propose, steer)
        assert changed.answer is None and changed.attempts[-1][1] == 'interrupted'
        o.control.execution = 'plan'
        assert not (await o.verified_candidates('solve', 'reason', strategies, propose, verify)).attempts
    asyncio.run(run())


def test_focus_respects_steering_complete_inputs_and_authority(tmp_path):
    from src.coding.focused_repair import propose, Replacement
    from src.coding.orchestration import scoped_schema
    o = setup(tmp_path, observer=True, focused_repair=True)
    actor = o.scheduler.nodes['main']
    actor.mode = 'repair'
    actor.task = 'Fix lib.py per rules.md'
    actor.memory.plan = ['check']
    o.supervisor.action('main', 'check', False, '1')
    packet = dict(task=actor.task, workspace={'paths':['lib.py','rules.md']}, remaining_turns=4,
                  active_failure={'status':'observed_failure','tool':'check','evidence_id':'1'},
                  inspected_content={'lib.py':'n = 0', 'test_lib.py':'n = 0'})
    assert not o.focused_repair(actor, o.ws, packet, {'edit'})
    packet['inspected_content']['rules.md'] = 'return one'
    assert not o.focused_repair(actor, o.ws, packet, {'read'})
    o.control.execution = 'plan'
    assert not o.focused_repair(actor, o.ws, packet, {'edit'})
    o.control.execution = 'auto'
    data = o.focused_repair(actor, o.ws, packet, {'edit'})
    assert data and not o.focused_repair(actor, o.ws, packet, {'edit'})

    async def generate(messages, schema, effort):
        assert schema is Replacement
        return schema(path=file, old='n = 0', new='n = 1')

    file = 'lib.py'
    result = asyncio.run(propose(generate, data, scoped_schema(Turn, {'edit'}), 'low'))
    assert result.tool == 'edit' and result.args['new'] == 'n = 1'
    with pytest.raises(ValueError):
        asyncio.run(propose(generate, data, scoped_schema(Turn, {'read'}), 'low'))
    for file in ('another.py', 'test_lib.py', 'rules.md'):
        with pytest.raises(ValueError):
            asyncio.run(propose(generate, data, scoped_schema(Turn, {'edit'}), 'low'))


def test_deadline_cancels_pending_generation():
    import time
    from src.coding.budget import BudgetExceeded
    from src.coding.control import SessionControl

    async def run():
        control = SessionControl()
        cancelled = asyncio.Event()
        async def generate():
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        control.deadline_at = time.time() + .04
        with pytest.raises(BudgetExceeded, match='deadline'):
            await asyncio.wait_for(control.call(generate), 1)
        assert cancelled.is_set() and not control._inflight
    asyncio.run(run())


def test_cross_branch_finding_then_parent_resume_then_root_return(tmp_path):
    """A local retry can surface a global question without implicitly closing either inbox."""
    (tmp_path / 'contract.txt').write_text('Reject duplicate IDs')
    packets = []

    class Model:
        async def __call__(self, messages, schema, effort):
            data = json.loads(messages[-1]['content'])
            packets.append(data)
            if len(packets) == 1:
                return schema.model_validate(dict(action='finish', return_to='parent',
                                                  summary='Should retries count as duplicates?'))
            return schema.model_validate(dict(action='finish', return_to='root',
                                              summary='Does retry safety override duplicate rejection?'))

    async def scenario():
        o = setup(tmp_path, Model())
        research, build = child(o, 'research'), child(o, 'build')
        source = child(o, 'contract', research.id)
        worker = child(o, 'retry policy', build.id)
        root = o.scheduler.nodes['main']
        assert (await o.workspace(source).execute('share', dict(path='contract.txt', start=1, end=1)))['ok']
        assert (await o.workspace(worker).execute('context', dict(action='follow', root=research.id)))['ok']
        await o.run_mind(worker)
        finding = packets[0]['cooperation']['recent_findings'][0]
        assert finding['author'] == source.id and finding['text'] == 'Reject duplicate IDs'
        assert worker.id in build.inbox and not root.inbox
        args = dict(id=worker.id, profile='reason', instructions='Check the global retry guarantee')
        denied = await o.ws.execute('resume_agent', args, readonly=True)
        assert not denied['ok'] and 'direct parent' in denied['output']
        resumed = await o.workspace(build).execute('resume_agent', args, readonly=True)
        assert resumed['ok'], resumed
        o.reconcile(build, 'resume_agent', resumed, args)
        assert len(packets) == 2 and packets[1]['phase'] == 'reason'
        assert 'global retry guarantee' in str(packets[1]['working_memory']['observations'])
        assert worker.status == 'partial'
        assert root.inbox[worker.id]['question'] == 'Does retry safety override duplicate rejection?'
        assert build.inbox[worker.id]['question'] == 'Should retries count as duplicates?'
        assert root.needs_followup and build.needs_followup
        read = dict(path='contract.txt', resolves=worker.id)
        result = await o.ws.execute('read', read, readonly=True)
        o.reconcile(root, 'read', result, read)
        assert not root.inbox and not root.needs_followup
        assert build.needs_followup and worker.status == 'partial'
        assert len(packets) == 2

    asyncio.run(scenario())
