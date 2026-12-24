"""No cloud calls. The VM tests use the real host sandbox."""
import importlib.util
import json
import shutil
import sys

import pytest

from src.coding.harness import CodingHarness, ProjectTurn, Turn, Workspace
from src.coding.native_tools import compile_tools
from src.coding.project_tools import ProjectTools, examples, validate
from src.runtime import hitl, run_context

SPEC = dict(name='twice', description='number to twice the number',
            code='function solve(data){return data*2}', tests='[[1,2],[0,0]]')
CALL = dict(name='twice', input='4')
vm = pytest.mark.skipif(not importlib.util.find_spec('quickjs') or not shutil.which(
    'sandbox-exec' if sys.platform == 'darwin' else 'bwrap'), reason='optional sandbox or JS runtime absent')


def test_opt_in_and_native_transport():
    def names(schema):
        return {f['function']['name'] for f in compile_tools(schema)}
    assert names(ProjectTurn) - names(Turn) == {'make_tool','use_tool'}
    assert not {'make_tool','use_tool'} & names(Turn)
    with pytest.raises(ValueError):
        examples([{'input':'x'},{'input':'y'}])
    assert examples([{'input':[1],'expected':False},{'input':{},'expected':True}]) == '[[[1],false],[{},true]]'


@pytest.mark.parametrize('bad', [
    {'tests':'[[1,1],[1,1]]'}, {'tests':'[[1,2]]'}, {'tests':'not json'},
    {'tests':'[[true,1],[NaN,2]]'}, {'name':'../foo'}, {'code':'x'*4097},
    {'description':'multi\nline'}, {'tests':'['*1024+']'*1024},
])
def test_bad_definition(bad):
    with pytest.raises(ValueError):
        validate(SPEC | bad)


@pytest.mark.asyncio
async def test_worker_and_plan_denied(tmp_path):
    with run_context.request_scope('blocked','operator'):
        ws = Workspace(tmp_path, tmp_path/'.sea', {})
        hitl.set_work_mode('auto')
        assert not (await ws.execute('make_tool', SPEC))['ok']
        ws.project_tools = ProjectTools(tmp_path,'session')
        assert not (await ws.execute('make_tool', SPEC, readonly=True))['ok']
        ws.owner_id = 'mind-1'
        assert not (await ws.execute('make_tool', SPEC))['ok']
        ws.owner_id = 'main'
        hitl.set_work_mode('plan')
        assert not (await ws.execute('make_tool', SPEC))['ok']
        assert not ws.project_tools.items
        ws._scratch.cleanup()


def test_symlink_store_refused(tmp_path):
    (tmp_path/'.sea').mkdir()
    (tmp_path/'.sea/project-tools').symlink_to(tmp_path)
    with pytest.raises(OSError):
        ProjectTools(tmp_path,'project')


@vm
@pytest.mark.asyncio
async def test_execution_isolation_and_promotion(tmp_path):
    with run_context.request_scope('success','operator'):
        hitl.set_work_mode('auto')
        ws = Workspace(tmp_path, tmp_path/'.sea', {})
        reg = ws.project_tools = ProjectTools(tmp_path,'project')
        for bad in [{'tests':'[[1,true],[0,0]]'}, {'tests':'[[1,3],[0,0]]'},
                    {'code':'function solve(data){return process.env}'},
                    {'code':'function solve(data){while(true){}}'},
                    {'code':'function solve(data){return require("fs")}'},
                    {'code':'function solve(data){return new ArrayBuffer(30000000)}'}]:
            assert not (await ws.execute('make_tool',SPEC | bad))['ok']
        assert not reg.items
        assert (await ws.execute('make_tool',SPEC))['ok']
        assert not ws.passed and ws.verified_revision == -1
        assert not (await ws.execute('make_tool',SPEC))['ok']
        assert not (await ws.execute('use_tool',dict(name='twice',data=1)))['ok']
        assert (await ws.execute('use_tool',CALL))['output']=='8'
        assert not reg.finish(ws,True,set())['saved']
        ws.passed.add('ok')
        ws.verified_revision = ws.revision
        assert not reg.finish(ws,True,{'ok'})['saved']
        reg.after_check(True)
        assert not reg.finish(ws,False,{'ok'})['saved']
        assert not reg.finish(ws,True,{'other'})['saved']
        ws.revision += 1
        assert not reg.finish(ws,True,{'ok'})['saved']
        ws.verified_revision = ws.revision
        assert reg.finish(ws,True,{'ok'})['saved']==['twice']
        assert not ProjectTools(tmp_path,'session').items
        ws.project_tools = ProjectTools(tmp_path,'project')
        assert (await ws.execute('use_tool',CALL))['project_tool']['reused']
        ws._scratch.cleanup()
    with run_context.request_scope('other','other'):
        assert not ProjectTools(tmp_path,'project').items
    with run_context.request_scope('again','operator'):
        entry, = (tmp_path/'.sea/project-tools').glob('*/*.json')
        entry.write_text(json.dumps(SPEC | {'description':'altered'}))
        assert not ProjectTools(tmp_path,'project').items


class Script:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.packets = []
    async def __call__(self, messages, schema, effort):
        self.packets.append(json.loads(messages[-1]['content']))
        action, args = next(self.actions)
        assert action in {f['function']['name'] for f in compile_tools(schema)}
        if action == 'finish':
            return schema(action='finish', summary='Verified.')
        return schema(action='tool',tool=action,args=args)
    def usage(self):
        return dict(tokens=0, calls=len(self.packets), cost=0)


@vm
@pytest.mark.asyncio
async def test_real_loop_across_sessions(tmp_path):
    config = dict(planning='adaptive', project_tools='project', learn=False, adaptive_tools=True, bounded_build=True,
                  checks={'basic':[sys.executable,'-I','-c','assert 1+1==2']},
                  required_checks=['basic'], max_turns=8, orchestration={'enabled':True,
                  'critic':{'enabled':False},'observer':False,'decision':{'max_calls':0}})
    for i in range(2):
        definition = dict(name='twice', description='double a number', js_body='return data * 2;',
                          examples=[dict(input=0,expected=0),dict(input=2,expected=4)])
        actions = [] if i else [('make_tool',definition)]
        model = Script(actions + [('use_tool',dict(name='twice',data=4)),('write',dict(path=f'out{i}.txt',content='8')),
                                  ('check',{'name':'basic'}),('finish',{})])
        with run_context.request_scope(f'round-{i}','operator'):
            hitl.set_work_mode('auto')
            result = await CodingHarness(tmp_path,model=model,config=config).run(
                'Compute double of four and run basic check',session_id=str(i))
        assert result['status']=='done',result['completion']
        assert bool(model.packets[0]['project_tools']) == bool(i)
        assert result['project_tools']['events'][-1]['reused'] == bool(i)
        assert result['project_tools']['saved'] == ([] if i else ['twice'])


def test_window_is_bounded_and_never_grants_new_tools():
    from types import SimpleNamespace
    from src.coding.tool_scope import build_window
    ws = SimpleNamespace(changed=set(), revision=0)
    reg = SimpleNamespace(items={}, attempts=0, used=set())
    available = {'make_tool','use_tool','write','edit','check'}
    state = {'remaining_turns':9}
    def window(step):
        return build_window(ws,reg,state,step,available)[0]
    assert 'make_tool' in window(0)
    assert 'make_tool' not in window(3)
    reg.attempts = 2
    assert window(2) == {'write'}
    reg.items = {'a':42}
    assert 'use_tool' in window(2)
    available.remove('use_tool')
    assert 'use_tool' not in window(2)
    state['remaining_turns'] = 3
    assert window(1)=={'write'}
    ws.changed.add('one')
    assert window(2)=={'check'}
    ws.last_check_revision = 0
    state['failed_checks'] = ['public']
    assert window(3)=={'edit'}
    ws.revision = 1
    assert window(4)=={'check'}
