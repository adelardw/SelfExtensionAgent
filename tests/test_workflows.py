import copy
import asyncio
import json
from pathlib import Path
import sys

import pytest

from src.coding.containment import clean_environment
from src.coding.continuation import ContinuationContext
from src.coding.evolution import CandidateWorkspace, cases, evolve, score
from src.coding.harness import CodingHarness, Turn, Workspace
from src.coding.packing import pack, size
from src.coding.request import fit_messages
from src.runtime import hitl


@pytest.fixture(autouse=True)
def auto(monkeypatch):
    monkeypatch.setattr(hitl, '_work_mode', {'': 'auto'})


class Script:
    def __init__(self, *steps):
        self.steps = list(steps)
        self.packets = []

    async def __call__(self, messages, schema, effort):
        self.packets.append(json.loads(messages[-1]['content']))
        return schema.model_validate(self.steps.pop(0))


PLAN = {'action': 'plan', 'plan': ['inspect','implement','check']}
FINISH = {'action': 'finish', 'summary': 'done'}


def tool(tool_name, **args):
    return {'action': 'tool', 'tool': tool_name, 'args': args}


def test_git_config_scrubbed_as_a_unit(monkeypatch,tmp_path):
    monkeypatch.setenv('GIT_CONFIG_COUNT', '1')
    monkeypatch.setenv('GIT_CONFIG_KEY_0', 'http.extraHeader')
    monkeypatch.setenv('GIT_CONFIG_VALUE_0', 'sensitive')
    env = clean_environment(tmp_path)
    assert 'sensitive' not in env.values()
    assert not {'GIT_CONFIG_COUNT', 'GIT_CONFIG_KEY_0', 'GIT_CONFIG_VALUE_0'} & env.keys()


def test_adaptive_hides_only_recoverable_observations(tmp_path):
    ws = Workspace(tmp_path, tmp_path/'.sea')
    first = ws.record({'ok': True, 'output': 'needle' * 700})
    packet = cases(False)[-1]
    memory = packet['working_memory']
    memory['observations'][0].update(output='needle'*700, evidence_id=first)
    memory['observations'].append({'tool':'read','output':'CURRENT', 'ok':True, 'args':{}})
    original = copy.deepcopy(packet)
    ctx = ContinuationContext(ws,'adaptive',target=1024)
    packed = ctx.prepare(packet)
    assert packet == original
    assert size(packed) < size(original)
    assert packed['continuation']['archived_source_paths'] == ['earlier.py']
    assert ctx.metrics['archived_sources'] == ctx.metrics['archived_observations_removed'] == 1
    assert 'needle' not in str(packed)
    assert packed['working_memory']['inspected_content']['current.py'] == 'CURRENT'
    assert packed['active_failure'] == packet['active_failure']
    assert ctx.archive.load(1)['state']['working_memory']['inspected_content'] == memory['inspected_content']
    assert 'needle' in ctx.archive.retrieve({'query':'needle'})['output']
    assert asyncio.run(ws.execute('evidence',{'id':first}))['output'] == 'needle'*700


def test_adaptive_wire_keeps_controls_and_fails_closed():
    data = cases(False)[1]
    data['active_failure']['output'] = 'failure'*2000
    packed = pack(data, 7, target=1200)
    messages = [{'role':'user','content':json.dumps(packed)}]
    actual, receipt = fit_messages(messages, Turn, 64000, 2048)
    assert json.loads(actual[-1]['content']) == packed
    assert receipt['context_archive_id'] == 7 and receipt['context_policy']=='adaptive'
    with pytest.raises(ValueError,match='context'):
        fit_messages(messages, Turn, 11000, 2048)


def fork(*tasks,role='inspect'):
    return {'action':'delegate','task':'Independent assignments','role':role,
            'branches':[{'mode':mode,'task':task} for mode,task in tasks]}


@pytest.mark.parametrize('slots',[1,3])
def test_recursive_team_shares_slots_and_node_budget_across_resume(tmp_path,slots):
    class Team(Script):
        active=peak=0
        async def __call__(self,messages,schema,effort):
            d=json.loads(messages[-1]['content'])
            if not d.get('depth'):
                return await super().__call__(messages,schema,effort)
            self.active+=1
            self.peak=max(self.peak,self.active)
            await asyncio.sleep(.002)
            self.active-=1
            assert not set(d['capabilities']) & {'edit','write','accept','run'}
            if d['depth']==1:
                if not d['working_memory']['plan']:
                    return schema.model_validate(PLAN)
                if not d['delegation_gate']['observations']:
                    return schema.model_validate(tool('tree'))
                if not d['subtasks']['items']:
                    return schema.model_validate(fork(('reason',d['task']+' bounds'),('inspect',d['task']+' tests')))
            return schema.model_validate(dict(FINISH,summary=d['task']+' done'))
    group=fork(('reason','complexity'),('inspect','API'),('review','risks'),('inspect','API'))
    model=Team(PLAN,tool('tree'),group,FINISH)
    cfg={'orchestration':{'enabled':True,'local_slots':slots,'isolated_writes':True,'decision':{'max_calls':0},
                          'max_nodes':10,'max_branches':3,'delegation_min_observations':1,'mind_turns':5}}
    agent=CodingHarness(tmp_path,model=model,config=cfg)
    async def run():
        return await asyncio.wait_for(agent.run('Analyze the project'),10)
    result=asyncio.run(run())
    assert result['status']=='done' and result['delegates']==1
    assert model.peak==slots
    views=list(agent.control.orchestrator.readviews.values())
    assert len({v.scratch for v in views}|{agent.workspace.scratch})==10
    assert all(not v.scratch.exists() for v in views)
    assert len(result['context_usage']['actors'])==10
    assert not result['critic_calls'] and not result['decision_usage']['calls']
    assert [a['depth'] for a in result['agents']].count(2)==6
    assert all(a['status']=='done' for a in result['agents']), result['agents']
    resumed=Script(FINISH)
    out=asyncio.run(CodingHarness(tmp_path,model=resumed,config=cfg).run('',resume=True))
    assert resumed.packets[0]['delegation_gate']['nodes_left']==0
    assert out['agents']==result['agents']


def test_waves_and_deferred_work_are_visible(tmp_path):
    class Wave(Script):
        async def __call__(self,messages,schema,effort):
            d=json.loads(messages[-1]['content'])
            if d.get('depth'):
                return schema.model_validate(FINISH)
            return await super().__call__(messages,schema,effort)
    model=Wave(PLAN,tool('tree'),fork(*[('inspect',str(n)) for n in range(7)]),tool('evidence',id='1'),FINISH)
    cfg={'orchestration':{'enabled':True,'max_nodes':6,'max_branches':2}}
    result=asyncio.run(CodingHarness(tmp_path,model=model,config=cfg).run('Inspect seven items'))
    assert len(result['agents'])==5
    assert 'delegation_recovery' in model.packets[-2]
    reports=model.packets[-2]['recent'][-1]['cognitive_branches']
    assert reports[-1]['status']=='deferred'
    assert [r['task'] for r in reports[-1]['pending']]==['5','6']


def test_swarm_authority_and_wire_schema(tmp_path):
    from src.coding.native_tools import compile_tools
    from src.coding.orchestration import scoped_schema
    schema=scoped_schema(Turn,{'read'},can_delegate=True)
    spec=next(d['function'] for d in compile_tools(schema) if d['function']['name']=='delegate')
    assert set(spec['parameters']['properties']['branches']['items']['required'])=={'mode','task'}
    assert '$ref' not in json.dumps(spec)
    with pytest.raises(ValueError):
        schema.model_validate(fork(('invalid','x')))
    group=fork(('implement','change service'))
    model=Script(PLAN,tool('tree'),group,FINISH)
    agent=CodingHarness(tmp_path,model=model,config={'orchestration':{'enabled':True,'isolated_writes':True}})
    result=asyncio.run(agent.run('Review'))
    assert not result['agents']
    assert 'Writable assignments' in str(model.packets[-1]['recent'])


def test_swarm_plan_does_not_spawn(tmp_path):
    model = Script(PLAN)
    agent = CodingHarness(tmp_path, model=model, config={'orchestration':{'enabled':True}})
    result = asyncio.run(agent.run('Plan only', execution='plan'))
    assert result['status'] == 'planned' and not result['delegates']


def test_project_requires_files_and_check_and_resumes_with_same_policy(tmp_path):
    check = {'unit':[sys.executable,'-B','-c','from app import x; assert x==2']}
    first = Script(PLAN, FINISH, tool('write',path='app.py',content='x=1\n'), tool('check',name='unit'))
    cfg = {'required_checks':['unit'],'max_failed_checks':1,'checks':check}
    result = asyncio.run(CodingHarness(tmp_path, model=first, config=cfg).run('Create app'))
    assert result['completion']['state'] == 'failed_check_limit'
    assert 'mandatory checks' in first.packets[2]['recent'][-1]['error']
    assert result['failed_check_rounds'] == 1 and not result['checks_passed']
    second = Script(tool('read',path='app.py'),tool('edit',path='app.py',old='x=1',new='x=2'),
                    tool('check',name='unit'),FINISH)
    result = asyncio.run(CodingHarness(tmp_path,model=second,config={'checks':check}).run('',resume=True))
    assert result['status']=='done'
    assert result['checks_passed']==['unit']


def test_loop_does_not_accept_a_claim_or_spin(tmp_path):
    cfg = {'required_checks':['unit'],'checks':{'unit':['true']},'stall_turns':2}
    agent = CodingHarness(tmp_path, model=Script(PLAN,FINISH,FINISH), config=cfg)
    result = asyncio.run(agent.run('Verify it'))
    assert result['completion']['state']=='no_progress' and not result['checks_passed']


def test_candidate_only_allows_single_file_edits(tmp_path):
    ws = CandidateWorkspace(tmp_path,tmp_path/'.sea',{})
    for name,args in [('run',{}),('edit',{'path':'packing.py','changes':[]}),
                      ('edit',{'path':'other.py','old':'x','new':'y'}),('check',{'name':'fake'}),
                      ('experiment',{}),('register_check',{}),('web',{})]:
        assert not asyncio.run(ws.execute(name,args))['ok']


def test_evaluator_rejects_smaller_but_incomplete_answers():
    inputs = cases(False)
    outputs = [pack(p,i+1,2000) for i,p in enumerate(inputs)]
    outputs[0].pop('task')
    with pytest.raises(ValueError,match='protected'):
        score(inputs,outputs)


@pytest.mark.parametrize('bad',[False,True])
def test_evolve_saves_only_a_patch_and_external_verdict(tmp_path,bad):
    source = Path(__file__).parents[1]/'src/coding/packing.py'
    before = source.read_bytes()
    old,new = ('return data if','return {} if') if bad else ('size(output) > 160','size(output) > 90')
    model = Script(PLAN, tool('read',path='packing.py'),tool('edit',path='packing.py',old=old,new=new),
                   tool('check',name='packing'), FINISH)
    result = asyncio.run(evolve(tmp_path,'Optimize large inputs',{'max_failed_checks':1},model=model))
    directory = Path(result['directory'])
    report = json.loads((directory/'report.json').read_text())
    assert report['decision'] == ('reject' if bad else 'review'), (report, model.packets[-1].get('recent',[])[-1])
    assert not report['installed'] and before == source.read_bytes()
    assert 'src/coding/packing.py' in (directory/'candidate.patch').read_text()
    assert not (tmp_path/'packing.py').exists()
    if not bad:
        assert report['holdout']['saved_bytes'] > 0 and report['development']['saved_bytes'] > 0


def test_real_default_has_no_auxiliary_model_calls(tmp_path,monkeypatch):
    from src.coding.critic import ContextCritic
    from src.coding.model import OpenRouterModel
    def forbidden(*args, **kwargs):
        pytest.fail('unexpected auxiliary client, contract or model request')
    monkeypatch.setattr(ContextCritic,'contract',forbidden)
    monkeypatch.setattr(OpenRouterModel,'__init__',forbidden)
    model = Script(PLAN,FINISH)
    agent = CodingHarness(tmp_path,model=model)
    result = asyncio.run(agent.run('Explain a concept'))
    assert result['status']=='done' and 'workflow' not in result
    assert not result['critic_calls'] and not result['decision_usage']['calls']
    assert agent.workspace.navigator.scorer is None
    assert not agent.control.orchestrator.observer_task
    assert len(model.packets) == 2


def test_adaptive_fits_actual_16k_window_before_truncating():
    data = {'task':'one task','phase':'implement','recent':[
        {'tool':'search','evidence_id':'1','ok':True,'output':'a'*2400},
        {'tool':'read','evidence_id':'2','ok':True,'output':'latest'}],
        'inspected_content':{'old':'o'*2200,'new':'n'*2200}}
    packet = pack(data, 7, target=8000)
    assert 'old' in packet['inspected_content']
    wire, receipt = fit_messages([{'role':'system','content':'x'*5100},
        {'role':'user','content':json.dumps(packet)}], Turn, 16384, 3072)
    sent = json.loads(wire[-1]['content'])
    assert size(sent) <= receipt['state_byte_limit']
    assert receipt['context_archive_id']==7 and receipt['masked_outputs']==1
    assert sent['recent'][-1] == data['recent'][-1]
    assert sent['inspected_content']['new']==data['inspected_content']['new']


def test_context_overflow_pauses_once_without_bad_output_retries(tmp_path):
    class NoSpace:
        calls = 0
        async def __call__(self, messages, schema, effort):
            self.calls += 1
            fit_messages(messages,schema,16384,3072)
    model = NoSpace()
    result = asyncio.run(CodingHarness(tmp_path,model=model,config={}).run('X'*20000))
    assert result['completion']['state']=='context_exhausted' and model.calls==1


def test_operator_check_cannot_be_substituted_or_forgotten_on_resume(tmp_path):
    config={'required_checks':['proof'],'max_turns':4,
            'checks':{'proof':[sys.executable,'-c','assert 1+1==2']}}
    model=Script(PLAN,tool('register_check',name='other',argv=['true']),tool('check',name='other'),FINISH)
    result=asyncio.run(CodingHarness(tmp_path,model=model,config=config).run('Check theorem'))
    assert result['status']=='paused' and result['agent_checks_passed']==['other']
    assert 'other' not in config['checks']
    resume=Script(tool('check',name='proof'),FINISH)
    resumed=asyncio.run(CodingHarness(tmp_path,model=resume,config={'checks':config['checks']}).run('',resume=True))
    assert resumed['status']=='done' and resumed['checks_passed']==['proof']
    assert resume.packets[0]['missing_checks']==['proof']
    with pytest.raises(ValueError,match='Missing preconfigured'):
        asyncio.run(CodingHarness(tmp_path,model=Script(),config={}).run('',resume=True))


def test_local_selection_does_not_inherit_remote_inference_config():
    from src.coding.workflows import select_backend
    cloud = {'backend':'openrouter','base_url':'https://openrouter.ai/api/v1','model':'flash',
             'allow_web':True,'orchestration':{'same_model':False,'local_slots':2}}
    for name in ('llama_cpp','ollama'):
        cfg=select_backend(cloud,name)
        assert cfg['base_url'].startswith('http://127.0.0.1:') and cfg['model']!='flash'
        assert cfg['orchestration']['same_model'] and cfg['orchestration']['local_slots']==1
        assert cfg['navigation']['backend']=='lexical' and not cfg['allow_web']
        with pytest.raises(ValueError,match='loopback'):
            select_backend(cloud,name,base_url=cloud['base_url'])


def test_task_guidance_composes_without_selecting_modes():
    from src.coding.workflows import guidance
    text=guidance("Check ML leakage and prove algorithm bounds",["Data.csv","Proof.lean"])
    for marker in ('held-out','totals','#print axioms','invariant'):
        assert marker in text
    assert not guidance('Hi',[])


def test_commands_are_local_and_preserve_task_text(tmp_path,monkeypatch,capsys):
    from src.coding import cli,terminal
    assert cli.main(['--workflows'])==0 and 'Lean' in capsys.readouterr().out
    monkeypatch.setattr(terminal,'PromptSession',lambda:None)
    console=terminal.DeveloperConsole(tmp_path,{})
    calls=[]
    async def record(task,**kwargs):
        calls.append((task,kwargs))
    monkeypatch.setattr(console,'start',record)
    for cmd in ('/workflows','/compact adaptive 4000','/critic on','/critic off','/budget'):
        asyncio.run(console.line(cmd))
    assert not calls and console.config['context_target_bytes']==4000
    assert not console.config['orchestration']['critic']['enabled']
    asyncio.run(console.line('Preserve "user\'s input"'))
    assert calls==[('Preserve "user\'s input"',{'resume':False})]
    console.workspace._scratch.cleanup()


def test_incomplete_swarm_disclosed_even_if_parent_finishes(tmp_path):
    class Partial(Script):
        async def __call__(self,messages,schema,effort):
            data=json.loads(messages[-1]['content'])
            if data.get('depth')==1:
                return schema.model_validate(tool('tree'))
            return await super().__call__(messages,schema,effort)
    cfg={'orchestration':{'enabled':True,'mind_turns':1}}
    agent=CodingHarness(tmp_path,model=Partial(PLAN,tool('tree'),fork(('review','Check inputs'),('inspect','Find API')),tool('evidence',id='1'),FINISH),config=cfg)
    result=asyncio.run(agent.run('Inspect'))
    assert [r['status'] for r in result['agents']]==['partial','partial']
    assert 'не завершена' in result['warnings'][0]
    resumed=asyncio.run(CodingHarness(tmp_path,model=Script(FINISH),config=cfg).run('',resume=True))
    assert resumed['agents']==result['agents'] and 'не завершена' in resumed['warnings'][0]


def test_lean_required_on_change_and_resume_without_substitution(tmp_path):
    label='lean:Proof.lean'
    model=Script(PLAN,tool('register_check',name=label,argv=['true']),
                 tool('write',path='Proof.lean',content='theorem ok : True := by trivial'),
                 tool('check',name='unit'),FINISH)
    cfg={'checks':{'unit':['true']},'max_turns':5}
    result=asyncio.run(CodingHarness(tmp_path,model=model,config=cfg).run('Write a proof'))
    assert result['status']=='paused' and result['required_checks']==[label]
    assert model.packets[-1]['checks'][label]==['lean','-DwarningAsError=true','./Proof.lean']
    resume=Script(FINISH)
    out=asyncio.run(CodingHarness(tmp_path,model=resume,config=dict(cfg,max_turns=1)).run('',resume=True))
    assert out['status']=='paused' and resume.packets[0]['missing_checks']==[label]


@pytest.mark.parametrize('lake',[False,True])
@pytest.mark.parametrize('code,valid',[
    ('theorem ok : True := by trivial',True),
    ('theorem ok : True := by sorry',False),
    ('axiom fake : False\\ntheorem ok : False := fake',False),
    ('theorem unrelated : True := by trivial',False),
])
def test_lean_real_snapshot(tmp_path,code,valid,lake):
    import shutil
    if not shutil.which('lean'):
        pytest.skip('offline Lean not installed')
    if lake:
        if not shutil.which('lake'):
            pytest.skip('offline Lake not installed')
        (tmp_path/'lakefile.toml').write_text('name = "proofs"')
    (tmp_path/'Proof.lean').write_text(code)
    label='lean:Proof.lean#ok'
    model=Script(PLAN,tool('check',name=label),FINISH)
    cfg={'required_checks':[label],'max_turns':3,'checks':{}}
    result=asyncio.run(CodingHarness(tmp_path,model=model,config=cfg).run('Verify an identity'))
    assert (result['status']=='done') is valid, model.packets[-1].get('recent')
    assert (label in result['checks_passed']) is valid
    assert (tmp_path/'Proof.lean').read_text()==code


def test_lean_lake_check_and_invalid_targets(tmp_path):
    from src.coding.lean import register,target
    (tmp_path/'lakefile.toml').write_text('name = "project"')
    ws=Workspace(tmp_path,tmp_path/'.sea',{})
    ws.changed.add('Data/Bounds.lean')
    assert register(ws)=={'lean:Data/Bounds.lean'}
    assert ws.checks['lean:Data/Bounds.lean']==['lake','lean','./Data/Bounds.lean','--','-DwarningAsError=true']
    for label in ('lean:../x.lean','lean:Proof.lean#ok\\n#eval 0','lean:x.txt'):
        with pytest.raises(ValueError):
            target(label)


def test_three_writable_workers_merge_only_after_inspection(tmp_path):
    workers={name:Script(PLAN,tool('write',path=name,content='ok'),tool('check',name='unit'),FINISH)
             for name in ('a.txt','b.txt','c.txt')}
    ids=['mind-1','mind-2','mind-3']
    class Writers(Script):
        async def __call__(self,messages,schema,effort):
            d=json.loads(messages[-1]['content'])
            if d.get('depth'):
                return await workers[d['task']](messages,schema,effort)
            if d.get('pending_proposals'):
                assert not any((tmp_path/path).exists() for path in workers)
            return await super().__call__(messages,schema,effort)
    model=Writers(PLAN,tool('tree'),fork(*[('implement',name) for name in workers],role='implement'),
                  tool('patch',ids=ids),tool('accept',ids=ids),tool('check',name='unit'),FINISH)
    cfg={'checks':{'unit':[sys.executable,'-c','from pathlib import Path; assert {p.read_text() for p in Path().glob("*.txt")}=={"ok"}']},
         'orchestration':{'enabled':True,'isolated_writes':True,'local_slots':3,'max_nodes':4,'mind_turns':4}}
    out=asyncio.run(CodingHarness(tmp_path,model=model,config=cfg).run('Write independent files'))
    assert out['status']=='done' and out['checks_passed']==['unit']
    assert [a['status'] for a in out['agents']]==['done']*3
    assert all((tmp_path/path).read_text()=='ok' for path in workers)


def test_vertical_return_resume_same_read_only_worker_with_another_profile(tmp_path):
    class Vertical(Script):
        calls=0
        async def __call__(self,messages,schema,effort):
            d=json.loads(messages[-1]['content'])
            if not d.get('depth'):
                return await super().__call__(messages,schema,effort)
            self.calls+=1
            assert not {'write','edit'} & set(d['capabilities'])
            if self.calls==1:
                return schema.model_validate(tool('read',path='api.txt'))
            if self.calls==2:
                return schema.model_validate(dict(FINISH,return_to='parent',summary='Which direction?'))
            assert d['phase']=='reason'
            assert 'api.txt' in d['working_memory']['inspected_content']
            assert 'Reverse' in json.dumps(d['working_memory']['observations'])
            return schema.model_validate(FINISH)
    (tmp_path/'api.txt').write_text('order')
    model=Vertical(PLAN,tool('tree'),fork(('inspect','Find order in api.txt')),
                   tool('resume_agent',id='mind-1',profile='implement'),
                   tool('resume_agent',id='mind-1',profile='reason',instructions='Reverse'),FINISH)
    h=CodingHarness(tmp_path,model=model,config={'orchestration':{'enabled':True,'isolated_writes':True}})
    result=asyncio.run(h.run('Determine order'))
    assert result['status']=='done' and model.calls==3 and len(result['agents'])==1
    assert model.packets[3]['returns'][0]['question']=='Which direction?'
    assert model.packets[4]['returns'] and 'returns' not in model.packets[-1]
    assert result['agents'][0]['mode']=='reason'


def test_horizontal_returns_bypass_rephrasing_and_close_individually(tmp_path):
    class Horizontal(Script):
        mid_calls=0
        async def __call__(self,messages,schema,effort):
            d=json.loads(messages[-1]['content'])
            if d.get('depth')==2:
                return schema.model_validate(dict(FINISH,return_to='root',summary=d['task']+'?'))
            if d.get('depth')==1:
                self.mid_calls+=1
                return schema.model_validate(fork(('auto','check A'),('auto','check B')))
            if d.get('returns'):
                assert not any(b['properties']['action']['const'] in {'delegate','finish'}
                               for b in schema.model_json_schema()['oneOf'])
            return await super().__call__(messages,schema,effort)
    (tmp_path/'rules.txt').write_text('A and B')
    model=Horizontal(PLAN,tool('tree'),fork(('auto','Nested inspection')),
                     tool('read',path='rules.txt'),tool('evidence',id='1',resolves='mind-2'),
                     tool('evidence',id='2',resolves='mind-2'),tool('evidence',id='2',resolves='mind-3'),FINISH)
    cfg={'context_policy':'adaptive','orchestration':{'enabled':True,'max_nodes':5,
            'delegation_min_observations':0,'local_slots':1}}
    h=CodingHarness(tmp_path,model=model,config=cfg)
    r=asyncio.run(asyncio.wait_for(h.run('Compare rules'),5))
    assert r['status']=='done' and model.mid_calls==1
    assert [len(d.get('returns',[])) for d in model.packets[3:]]==[2,2,2,1,0]
    assert {q['question'] for q in model.packets[3]['returns']}=={'check A?','check B?'}
    assert not h.control.scheduler.nodes['main'].inbox


def test_team_pack_keeps_unresolved_questions_and_recovers_whole_reports(tmp_path):
    ws=Workspace(tmp_path,tmp_path,{})
    c=ContinuationContext(ws,'adaptive',target=1700)
    report={'id':'mind-1','summary':'stable answer '*25}
    packet={'task':'parser','human_steering':[{'id':'1','text':'Important'}],
            'returns':[{'from':'mind-3','question':'Preserve ABI?'}],
            'recent':[{'cognitive_branches':[report]}],
            'subtasks':{'items':[report.copy()]},
            'cooperation':{'peers':[report.copy()],'recent_findings':[{'id':'x','text':'duplicate'}]},
            'shared_context':[{'id':'x','text':'unrelated '*110,'evidence':['7']},
                              {'id':'y','text':'parser '*65,'evidence':['8']}]}
    sent=c.prepare(packet)
    assert sent['returns']==packet['returns'] and sent['human_steering']==packet['human_steering']
    assert json.dumps(sent).count(report['summary'])==1
    assert sent['shared_context'][0]=={'id':'x','archived':True,'evidence':['7']}
    assert sent['shared_context'][1]['text']==packet['shared_context'][1]['text']
    assert size(sent)<size(packet)
    assert c.archive.load(1)['state']['shared_context']==packet['shared_context']
    ws._scratch.cleanup()


def test_draft_survives_pause_can_be_read_and_cannot_replace_check(tmp_path):
    cfg={'checks':{'unit':[sys.executable,'-B','-c','pass']},'required_checks':['unit'],
         'max_turns':1, 'context_policy':'adaptive', 'planning':'adaptive'}
    attempt=Script(dict(FINISH,summary='draft with value 257'))
    first=asyncio.run(CodingHarness(tmp_path,model=attempt,config=cfg).run('Determine the value'))
    assert first['status']=='paused' and not first['checks_passed']
    ref=first['completion']['unverified_drafts'][0]['context_id']
    assert '257' not in first['final_answer']
    more=Script(tool('evidence',context_id=ref),tool('check',name='unit'),FINISH)
    resumed=asyncio.run(CodingHarness(tmp_path,model=more,config=dict(cfg,max_turns=3)).run('',resume=True))
    assert more.packets[0]['previous_drafts']['unverified'][0]['context_id']==ref
    assert 'draft with value 257' in more.packets[1]['recent'][-1]['output']
    assert not more.packets[1]['verified']
    assert resumed['status']=='done' and resumed['checks_passed']==['unit']


def test_drafts_do_not_cross_steering_revision_or_tampered_frames(tmp_path):
    ws=Workspace(tmp_path,tmp_path/'.sea')
    ctx=ContinuationContext(ws,'adaptive')
    ctx.remember_draft('old',1,[])
    ctx.remember_draft('old',1,[])
    assert len(ctx.drafts)==1 and not ctx.draft_refs(2)
    ws.revision+=1
    assert not ctx.draft_refs(1)
    ctx.remember_draft('new',1,['unit'])
    ctx.archive.path('2.json').write_text('{}')
    resumed=ContinuationContext(ws,'adaptive')
    resumed.recover_drafts(ctx.drafts,1)
    assert not resumed.drafts
    ws._scratch.cleanup()


def test_computation_spill_preserves_newest_result_and_recovers_oldest(tmp_path):
    ws=Workspace(tmp_path,tmp_path/'.sea')
    ctx=ContinuationContext(ws,'adaptive',target=1024)
    data=[{'evidence_id':ws.record({'output':str(i)*790}), 'output':str(i)*790,
           'tool':'math','args':{'expr':str(i)}} for i in [1,2,3]]
    sent=ctx.prepare({'task':'compare','completed_results':data})
    assert sent['completed_results'][0]=={'tool':'math','evidence_id':'1','archived':True}
    assert sent['completed_results'][-1]==data[-1]
    assert ctx.archive.load(1)['state']['completed_results']==data
    _,receipt=fit_messages([{'role':'user','content':json.dumps(sent)}],Turn,16384,1024)
    assert receipt['archived_results']==['1','2'] and receipt['completed_results']==['3']
    ws._scratch.cleanup()


def test_failed_file_worker_requires_fresh_matching_observation(tmp_path):
    class Missing(Script):
        async def __call__(self,messages,schema,effort):
            d=json.loads(messages[-1]['content'])
            if d.get('depth'):
                return schema.model_validate(tool('tree'))
            return await super().__call__(messages,schema,effort)
    for name in ('one.txt','two.txt'):
        (tmp_path/name).write_text('input')
    model=Missing(PLAN,tool('tree'),fork(('inspect','Sum one.txt')),tool('read',path='two.txt'),
                  tool('evidence',id='3',resolves='mind-1'),tool('read',path='one.txt'),FINISH)
    h=CodingHarness(tmp_path,model=model,config={'orchestration':{'enabled':True,'mind_turns':1}})
    result=asyncio.run(h.run('Determine sum'))
    assert [len(d.get('returns',[])) for d in model.packets[3:]]==[1,1,1,0]
    assert result['status']=='done'
