"""Concurrent modes cooperate through evidence, without merging private contexts."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from src.coding.control import SessionControl
from src.coding.decision import Branch
from src.coding.harness import CodingHarness, Turn, Workspace
from src.coding.orchestration import Orchestrator
from src.coding.request import fit_messages
from src.coding.supervisor import Supervisor


def setup(tmp_path, model=None, backend='openrouter', **config):
    directory = tmp_path/'.sea'/'coding'/'parallel'
    directory.mkdir(parents=True,exist_ok=True)
    ws, control = Workspace(tmp_path, directory, {}), SessionControl()
    model = model or SimpleNamespace()
    supervisor = Supervisor(directory, control, model, False)
    control.supervisor = supervisor
    harness = CodingHarness(tmp_path, model=model, config={'backend':backend, 'navigation':{'backend':'lexical'}})
    harness.control = control
    return Orchestrator(harness, ws, supervisor, {'critic':{'enabled':False},
        'decision':{'max_calls':0}, 'local_slots':1, 'cloud_slots':2, **config})


@pytest.mark.parametrize('backend,expected',[('openrouter',2),('ollama',1),('local',1)])
def test_cloud_slots_do_not_increase_local_concurrency(tmp_path, backend, expected):
    o = setup(tmp_path, backend=backend)
    assert o.scheduler.slot_limit == expected


def test_parallel_modes_and_nested_children_release_generation_slots(tmp_path):
    async def scenario():
        o = setup(tmp_path, max_nodes=7, max_depth=3)
        active = peak = 0
        both_started = asyncio.Event()
        release = asyncio.Event()

        async def generation():
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            if active == 2: both_started.set()
            try:
                await release.wait()
            finally:
                active -= 1

        async def runner(node):
            await o.scheduler.call(node, generation)
            if node.depth == 1:
                await o.scheduler.group(node.id, [Branch(mode='review',task='nested '+node.id,tools=['read'])], runner)
            return 'completed own assignment'

        task = asyncio.create_task(o.scheduler.group('main', [
            Branch(mode=mode,task=mode,tools=[]) for mode in ('plan','research','implement')], runner))
        await asyncio.wait_for(both_started.wait(), 2)
        assert active == peak == 2 and not task.done()
        release.set()
        results = await asyncio.wait_for(task, 2)
        assert peak == 2 and len(o.scheduler.nodes) == 7
        assert all(row['status']=='done' for row in results)
        assert len([n for n in o.scheduler.nodes.values() if n.depth==2]) == 3
        assert not o.control._inflight
    asyncio.run(scenario())


def test_cancelling_group_finishes_children_and_retains_status(tmp_path):
    async def scenario():
        o = setup(tmp_path)
        started = asyncio.Event()

        async def runner(node):
            async def block():
                if len(o.control._inflight)==2: started.set()
                await asyncio.Event().wait()
            await o.scheduler.call(node, block)

        task = asyncio.create_task(o.scheduler.group('main', [
            Branch(mode=mode,task=mode,tools=[]) for mode in ('research','review')], runner))
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError): await task
        assert not o.control._inflight
        retained = json.loads((o.ws.directory/'minds.json').read_text())
        assert all(n['status']=='interrupted' for n in retained if n['id']!='main')
    asyncio.run(scenario())


def test_readonly_worker_shares_without_source_authority(tmp_path):
    async def scenario():
        o = setup(tmp_path)
        (tmp_path/'value.py').write_text('value = 7\n')
        node = o.scheduler.create('main', Branch(mode='research',task='find value',tools=[]))
        ws = o.workspace(node)
        eid = o.ws.record(await ws.execute('read',{'path':'value.py'}))
        assert 'share' in node.tools and not {'edit','write','run'} & node.tools
        result = await ws.execute('share', {'text':'Observed value 7','evidence':[eid], 'files':['value.py']})
        item = json.loads(result['output'])
        assert item['author'] == node.id and o.ws.board.valid(item)
        o.scheduler.switch(node.id, 'implement')
        assert not {'edit','write','run'} & node.tools
        assert node.memory is o.scheduler.nodes[node.id].memory
    asyncio.run(scenario())


def test_shared_finding_uses_publisher_snapshot_and_rejects_other_sessions(tmp_path):
    o = setup(tmp_path, isolated_writes=True)
    (tmp_path/'value.py').write_text('value = 1\n')
    node = o.scheduler.create('main', Branch(mode='implement',task='change value',tools=[]))
    ws = o.workspace(node)
    (ws.root/'value.py').write_text('value = 2\n')
    eid = o.ws.record({'ok':True,'output':'observed value = 2 in child'})
    item = ws.board.publish('Child has value 2',[eid],['value.py'],workspace=ws)
    assert item['author'] == node.id and ws.board.valid(item,ws)
    assert not ws.board.valid(item,o.ws)  # same path, different snapshot
    (tmp_path/'value.py').write_text('value = 2\n')
    assert ws.board.valid(item,o.ws)
    other_dir = tmp_path/'.sea'/'coding'/'other'
    other_dir.mkdir()
    other = Workspace(tmp_path,other_dir,{})
    with pytest.raises(ValueError,match='same session'):
        ws.board.publish('cross-session',[eid],workspace=other)


def test_concurrent_workers_see_finding_next_step_without_private_transcript(tmp_path):
    async def scenario():
        (tmp_path/'value.py').write_text('value = 7\n')
        started, published = asyncio.Event(), asyncio.Event()
        calls, packets = {}, []

        class Model:
            async def __call__(self, messages, schema, effort):
                packet = json.loads(messages[-1]['content'])
                name = packet['task']
                calls[name] = calls.get(name,0)+1
                n = calls[name]
                if n == 1:
                    if len(calls) == 2: started.set()
                    await started.wait()
                    return schema.model_validate({'action':'tool','tool':'read','args':{'path':'value.py'}})
                if name == 'publisher':
                    if n == 2:
                        return schema.model_validate({'action':'tool','tool':'share','args':{
                            'text':'Observed value 7','evidence':packet['working_memory']['evidence_ids'][-1:],
                            'files':['value.py'],'trigger':'unrelated search terms'}})
                    published.set()
                    return schema.model_validate({'action':'finish','summary':'Published observation.'})
                if n == 2:
                    await published.wait()
                    return schema.model_validate({'action':'tool','tool':'evidence','args':{
                        'id':packet['working_memory']['evidence_ids'][-1]}})
                packets.append(packet)
                return schema.model_validate({'action':'finish','summary':'Reviewed available evidence.'})

        o = setup(tmp_path, Model())
        branches = [Branch(mode=mode,task=task,tools=[]) for mode,task in
                    [('research','publisher'),('review','consumer')]]

        async def runner(node):
            if node.task=='publisher':
                node.memory.observations.append({'private_note':'PRIVATE_TRANSCRIPT_MARKER'})
            return await o.run_mind(node)

        results = await asyncio.wait_for(o.scheduler.group('main',branches,runner), 5)
        assert all(r['status']=='done' for r in results), results
        packet = packets[-1]
        assert 'PRIVATE_TRANSCRIPT_MARKER' not in json.dumps(packet)
        findings = packet['cooperation']['recent_findings']
        assert any(f['text']=='Observed value 7' for f in findings)
        peer = next(p for p in packet['cooperation']['peers'] if p['task']=='publisher')
        assert peer['mode']=='research' and peer['status']=='done'
        _, receipt = fit_messages([{'role':'system','content':'Act'},{'role':'user','content':json.dumps(packet)}],Turn,32768,1024)
        assert {f['id'] for f in findings} == set(receipt['peer_findings'])
        assert peer['id'] in receipt['peers']
        (tmp_path/'value.py').write_text('value = 8\n')
        consumer = next(n for n in o.scheduler.nodes.values() if n.task=='consumer')
        assert not o.cooperation(consumer,o.workspace(consumer))['recent_findings']
    asyncio.run(scenario())


def test_isolated_assignment_blocks_board_parent_and_evidence_on_resume(tmp_path):
    async def scenario():
        o = setup(tmp_path, isolated_writes=True)
        o.update_main('Check project','implement','UNRELATED',['verify'],[],{},
                      {'left/x.py':'left', 'right/x.py':'right'})
        eid=o.ws.record({'output':'UNRELATED'})
        o.scheduler.nodes['main'].memory.evidence=[eid]
        o.ws.context_snapshot={'contents':'UNRELATED'}
        o.ws.board.publish('UNRELATED',[eid],workspace=o.ws)
        for policy, expected in [('auto',{'left/x.py':'left'}),('shared',{'left/x.py':'left','right/x.py':'right'})]:
            child=o.scheduler.create('main',Branch(mode='review',task='Inspect left/x.py',tools=[],context=policy))
            assert child.memory.reads==expected
        blind=o.scheduler.create('main',Branch(mode='review',task='Независимая проверка left/x.py',tools=[]))
        nested=o.scheduler.create(blind.id,Branch(mode='reason',task='Details',tools=[],context='shared'))
        o.control.post('Keep operator constraint',interrupt=False)
        for node in (blind,nested):
            assert node.context=='isolated' and not node.memory.reads and not node.memory.evidence
            assert 'UNRELATED' not in json.dumps(node.memory.inherited)
            assert 'share' not in node.tools and o.control.instructions(node.id)
            ws=o.workspace(node)
            assert not o.cooperation(node,ws) and not ws.navigator.inventory()
            assert 'UNRELATED' not in (await ws.execute('context',{'query':'UNRELATED'}))['output']
            assert not (await ws.execute('evidence',{'id':eid}))['ok']
            assert not (await ws.execute('evidence',{'id':'0'}))['ok']
        own=o.ws.record({'output':'actual observation'})
        o.record_observation(nested,'read',{'ok':True},own)
        nested.status='partial'
        o.return_question(nested,'root','Which file?')
        await o.close()
        resumed=setup(tmp_path,isolated_writes=True,resume=True)
        restored=resumed.scheduler.nodes[nested.id]
        assert restored.context=='isolated' and restored.own_evidence==[own]
        assert resumed.scheduler.nodes['main'].inbox[nested.id]['question']=='Which file?'
        assert (await resumed.workspace(restored).execute('evidence',{'id':own}))['ok']
        assert not (await resumed.workspace(restored).execute('evidence',{'id':eid}))['ok']
        await resumed.close()
    asyncio.run(scenario())


def test_rank_coverage_cost_and_progress_do_not_override_explicit_assignment():
    from src.coding.coordination import Allocation
    def branch(task,mode='auto'):
        return Branch(mode=mode,task=task,tools=[])
    cold=Allocation([])
    assert cold.assign(branch('Докажи инвариант')).mode=='reason'
    assert cold.assign(branch('Find counterexample')).mode=='review'
    assert cold.assign(branch('Run tests')).mode=='inspect'
    assert cold.assign(branch('Run tests'),checks=True).mode=='verify'
    assert cold.assign(branch('Read official docs'),web=True).mode=='research'
    assert cold.assign(branch('Edit changes')).mode=='inspect'
    jobs=[branch(t,'inspect') for t in ['inspect syntax parser','inspect syntax parser again','test ABI']]
    assert cold.wave(jobs,[],2,None)==[jobs[0],jobs[2]]
    history=[SimpleNamespace(depth=1,mode=m,status=status,observed=True,tokens=t) for m,status,t in
             [('reason','partial',2100),('reason','done',1900),('review','done',450),('review','done',550)]]
    policy=Allocation(history)
    assert policy.assign(branch('prove complexity or find counterexample')).mode=='review'
    assert policy.assign(branch('prove complexity or find counterexample','reason')).mode=='reason'
    slow,fast=branch('bounds','reason'),branch('edge cases','review')
    assert policy.wave([slow,fast],[],2,1000)==[fast]
    assert policy.wave([slow,fast],[],2,499)==[]


def test_costs_include_descendants_without_rewarding_prefetch_or_last_mode():
    from src.coding.coordination import Allocation
    a = SimpleNamespace(id='a', parent='main', initial_mode='plan', mode='reason', tokens=500,
                        status='done', observed=True, depth=1)
    b = SimpleNamespace(id='b', parent='a', mode='inspect', tokens=1100,
                        status='done', observed=False, depth=2)
    policy = Allocation([a,b])
    assert policy.estimate('plan') == 1600
    assert policy.estimate('inspect') == 1100
    assert policy.estimate('reason') != 500
    a.observed, a.status = False, 'partial'
    assert Allocation([a,b]).estimate('plan') == 1600
    job = Branch(mode='plan',task='check parse.py syntax',tools=[])
    assert not Allocation([]).wave([job], [], 1, 1500)
    again = job.model_copy(update={'task':'Check parse.py syntax!'})
    assert not policy.wave([again], [job], 1, None)
    blind = again.model_copy(update={'context':'isolated'})
    assert policy.wave([blind], [job], 1, None) == [blind]


def test_auto_sources_are_bounded_and_file_questions_require_source_evidence(tmp_path):
    o = setup(tmp_path)
    paths = ['parse_csv.py', 'other.txt', 'newest.py']
    parent = o.update_main('Check files', 'implement', '', [], [],
                           dict.fromkeys(paths,'digest'),dict.fromkeys(paths,'body'))
    child = o.scheduler.create('main', Branch(mode='review', task='Check CSV handling', tools=[]))
    assert set(child.memory.files) == set(child.memory.reads) == {'parse_csv.py','newest.py'}
    assert child.memory.inherited['other_sources'] == 1
    child.task = 'Read parse_csv.py'
    o.queue_question(child, parent, 'Which header?')
    o.record_observation(parent, 'math', {'ok':True}, '1')
    o.reconcile(parent,'evidence',{'ok':True},{'id':'1','resolves':child.id})
    assert parent.needs_followup and child.id in parent.inbox
    o.reconcile(parent,'read',{'ok':True},{'path':'parse_csv.py'})
    assert not parent.needs_followup
    asyncio.run(o.close())


def test_cycle_and_overlapping_writes_dont_create_wasteful_children(tmp_path):
    async def scenario():
        o=setup(tmp_path,isolated_writes=True,root_delegation_min_observations=0,delegation_min_observations=0)
        o.update_main('original task','implement','',[],[],{})
        sub=o.scheduler.create('main',Branch(mode='review',task='narrow review',tools=[]))
        with pytest.raises(ValueError,match='ancestor'):
            await o.delegate('original task',parent=sub.id)
        async def run(node):
            return node.task
        o.run_mind=run
        reports=await o.dispatch(Turn(action='delegate',task='change project',role='implement',branches=[
            {'mode':'implement','task':'change a.py'},{'mode':'repair','task':'fix a.py'},
            {'mode':'implement','task':'change B.py'}]))
        assert [x['status'] for x in reports]==['done','done','deferred']
        assert reports[-1]['pending'][0]['task']=='fix a.py'
        await o.close()
    asyncio.run(scenario())


def test_exact_inspection_reuse_invalidated_by_source_steering_and_evidence(tmp_path):
    class Inspect:
        async def __call__(self,messages,schema,effort):
            d=json.loads(messages[-1]['content'])
            assert set(d['working_memory']['inspected_content'])=={'api.txt'}
            return schema.model_validate({'action':'finish','summary':'Read exact source.'})
    async def scenario():
        path=tmp_path/'api.txt'
        path.write_text('v1')
        (tmp_path/'other.txt').write_text('UNRELATED')
        o=setup(tmp_path,Inspect(),worker_source_bytes=1500,root_delegation_min_observations=0)
        o.update_main('Check source','implement','',[],[],{})
        async def run(context='auto'):
            turn=Turn(action='delegate',task='Locate version',branches=[
                {'mode':'inspect','task':'Read api.txt','context':context}])
            return (await o.dispatch(turn))[0]
        first=await run()
        assert first['status']=='done'
        second=await run()
        assert second['reused'] and second['id']==first['id'] and o.scheduler.created==1
        path.write_text('v2')
        assert (await run())['id']=='mind-2'
        o.control.post('Check literal spelling',interrupt=False)
        assert (await run())['id']=='mind-3'
        evidence=o.scheduler.nodes['mind-3'].memory.evidence[-1]
        (o.ws.directory/(evidence+'.json')).write_text('{}')
        assert (await run())['id']=='mind-4'
        assert (await run('isolated'))['id']=='mind-5'
        assert (await run('shared'))['id']=='mind-6'
        await o.close()
    asyncio.run(scenario())
