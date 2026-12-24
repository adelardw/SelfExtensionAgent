import asyncio
import importlib.util
import json
import shutil
import sys

import pytest

from src.coding.budget import budget_for
from src.coding.harness import CodingHarness, Workspace
from src.coding.supervisor import _active
from src.coding.swarm_search import Selection
from src.runtime import hitl


@pytest.fixture(autouse=True)
def auto(monkeypatch):
    monkeypatch.setattr(hitl, '_work_mode', {'': 'auto'})


class Lab(Workspace):
    async def preview_candidate(self, name, path, source):
        assert not self.path(path).exists() and not self.passed
        self.tried = getattr(self, "tried", []) + [source]
        return {'ok': source.startswith('pass'), 'output': 'diagnostic for ' + source}

    async def snapshot_check(self, name, network=False):
        return {'ok': self.path('answer.txt').read_text().startswith('pass'), 'output': 'actual'}


class Script:
    def __init__(self, original='wrong', proposals=('pass1', 'pass2', 'pass1')):
        self.packets, self.n, self.parallel, self.active = [], 0, 0, 0
        self.original = original
        self.proposals = iter(proposals)

    def usage(self):
        return {'tokens': 0, 'calls': self.n+len(self.packets)}

    async def __call__(self, messages, schema, effort):
        with budget_for(self).reserve(100) as reservation:
            reservation.sent = True
        if _active.get() == 'main':
            self.n += 1
            if self.n == 1:
                return schema.model_validate({'action': 'tool', 'tool': 'write',
                    'args': {'path': 'answer.txt', 'content': self.original}})
            if self.n == 2:
                return schema.model_validate({'action': 'tool', 'tool': 'check', 'args': {'name': 'unit'}})
            return schema.model_validate({'action': 'finish', 'summary': 'finished'})
        packet = json.loads(messages[-1]['content'])
        self.packets.append(packet)
        self.active += 1
        self.parallel = max(self.parallel, self.active)
        await asyncio.sleep(.005)
        self.active -= 1
        if schema is Selection:
            return schema(choice=1, counterexample='sample')
        return schema(content=next(self.proposals))


def run(tmp_path, model, mode='adaptive', *, depth=2, groups=1, calls=12, lab=Lab, **kwargs):
    config = {'model': 'tiny', 'checks': {'unit':['unit']}, 'required_checks': ['unit'],
                  'planning': 'adaptive', 'max_turns': 5, 'bounded_build': True, 'max_delegates': groups,
                  'swarm_search': mode, 'orchestration': {'enabled': True, 'decision': {'max_calls':0},
                  'local_slots': 3, 'max_nodes': 7, 'max_depth': depth, 'max_branches': 3,
                  'allocation': {'enabled': True, 'max_model_calls': calls, 'integration_calls': 5, 'consult_after': 0}}}
    config.update(kwargs)
    if config.get('swarm_policy') == 'evolved':
        config['model'] = 'qwen/qwen3.5-9b'
    engine = CodingHarness(tmp_path, model=model, workspace_factory=lab, config=config)
    result = asyncio.run(engine.run('Create answer.txt and check it'))
    return engine, result


def test_parallel_dedup_selection_and_real_verification(tmp_path):
    model = Script()
    engine, result = run(tmp_path, model)
    assert result['status'] == 'done' and result['checks_passed'] == ['unit']
    assert (tmp_path/'answer.txt').read_text() == 'pass2'
    assert model.parallel == 3
    assert model.packets[0]['failure'] == 'diagnostic for wrong'
    assert all('draft' not in p and 'failure' not in p for p in model.packets[1:])
    assert model.packets[-1]['candidates'] == ['pass1','pass2']
    assert engine.workspace.tried == ['wrong','pass1','pass2']
    assert engine.token_budget.aux_calls == 4 and engine.token_budget.main_calls == 3
    assert all(not n.tools for k,n in engine.control.orchestrator.scheduler.nodes.items() if k != 'main')


def test_descendant_with_selective_handoff(tmp_path):
    model = Script(proposals=('a','bb','ccc','pass'))
    engine, result = run(tmp_path, model)
    assert result['status'] == 'done'
    child = engine.control.orchestrator.scheduler.nodes['mind-4']
    assert child.depth == 2 and child.parent == 'mind-1'
    assert model.packets[-1]['draft'] == 'a' and model.packets[-1]['failure'] == 'diagnostic for a'


@pytest.mark.parametrize('mode, groups, calls, expected', [
    ('flat',1,12,3), ('adaptive',1,12,0), ('adaptive',0,12,0), ('off',1,12,0), ('flat',1,6,1)])
def test_abstain_flat_and_integration_reserve(tmp_path, mode, groups, calls, expected):
    model = Script('pass')
    engine, result = run(tmp_path, model, mode, groups=groups, calls=calls)
    assert result['status'] == 'done' and result['checks_passed'] == ['unit']
    assert len(model.packets) == expected
    assert engine.token_budget.main_calls == 3
    assert all('draft' not in p for p in model.packets)
    assert (tmp_path/'answer.txt').read_text() == 'pass'


def test_snapshot_is_never_an_acceptance_receipt(tmp_path):
    engine, result = run(tmp_path, Script(), lab=Workspace,
        checks={'unit':[sys.executable,'-I','-c',
                        ('import pathlib; assert pathlib.Path("answer.txt").read_text().startswith("pass"); '
                        'pathlib.Path("marker").touch()')]})
    assert result['checks_passed'] == ['unit']
    assert (tmp_path/'answer.txt').read_text() == 'pass2'
    assert not (tmp_path/'marker').exists() and engine.workspace.revision == 1


def test_change_during_previews_discards_turn(tmp_path):
    class Concurrent(Lab):
        async def preview_candidate(self, *args):
            (self.root/'changed.py').write_text('# external edit')
            return await super().preview_candidate(*args)
    engine, _result = run(tmp_path, Script(), lab=Concurrent, max_turns=1)
    assert not (tmp_path/'answer.txt').exists()
    assert not engine.workspace.passed


def test_no_further_depth(tmp_path):
    model = Script(proposals=('a','bb','ccc','pass'))
    engine, _result = run(tmp_path, model, depth=1, max_turns=1)
    assert len(model.packets) == 3
    assert not engine.workspace.passed
    assert (tmp_path/'answer.txt').read_text() == 'wrong'


def test_relevant_lean_signatures_are_bounded_and_exclude_proofs():
    from src.coding.swarm_context import signatures
    text = ('variable {β : Type}\n\ndef key (x : Nat) := x\n\n'
            'theorem identity (x : Nat) : key x = x := by\n  exact rfl\n\n'
            'theorem hidden : True := by trivial\n')
    packet = signatures(text, 'theorem goal : key x = x := by', 150)
    assert 'def key' in packet and 'theorem identity' in packet
    assert 'hidden' not in packet and 'exact rfl' not in packet
    assert len(packet.encode()) <= 150


def test_auto_context_and_collision_safety():
    from src.coding.coordination import conflicts_with, independent_targets, inherit
    from src.coding.minds import Mind
    paths = {'a/api.py','b/api.py'}
    parent = Mind('main','','implement','task',0,frozenset())
    parent.memory.files = dict.fromkeys(paths,'hash')
    parent.memory.reads = dict.fromkeys(paths,'body')
    child = Mind('child','main','inspect','Read api.py',1,frozenset())
    inherit(parent,child)
    assert child.memory.inherited['ambiguous_sources'] == ['api.py']
    assert not child.memory.files and not child.memory.reads
    child.task = 'Read a/api.py'
    inherit(parent,child)
    assert set(child.memory.reads) == {'a/api.py'}
    assert independent_targets(paths | {'api.py'}) == paths
    assert conflicts_with(paths,{'api.py'}) and not conflicts_with({'a/api.py'},{'b/api.py'})


def test_draft_search_cannot_grant_tools_or_replace_final_check(tmp_path):
    class Reject(Lab):
        async def snapshot_check(self, name, network=False):
            return {'ok':False, 'output':'new failure'}
    engine, result = run(tmp_path, Script(), lab=Reject, max_turns=2)
    assert not engine.workspace.passed
    assert result['status'] != 'done'
    assert result['swarm_search'][-1]['replaced']


def test_steering_cancels_adoption(tmp_path):
    class Steering(Lab):
        async def preview_candidate(self, *args):
            self.orchestrator.control.post('pause and inspect',interrupt=False)
            return await super().preview_candidate(*args)
    model = Script()
    engine, _ = run(tmp_path, model, lab=Steering, max_turns=1)
    assert not (tmp_path/'answer.txt').exists() and not model.packets
    assert not engine.workspace.passed


def test_real_edit_replaces_only_the_observed_region(tmp_path):
    class Edit(Script):
        async def __call__(self, messages, schema, effort):
            if _active.get() != 'main':
                return await super().__call__(messages, schema, effort)
            with budget_for(self).reserve(100) as reservation:
                reservation.sent = True
            self.n += 1
            if self.n == 1:
                return schema(action='tool',tool='read',args={'path':'answer.txt'})
            if self.n in (2,4):
                return schema(action='tool',tool='check',args={'name':'unit'})
            if self.n == 3:
                return schema(action='tool',tool='edit',args={'path':'answer.txt','old':'wrong','new':'bad'})
            return schema(action='finish',summary='done')

    path = tmp_path/'answer.txt'
    path.write_text('prefix wrong suffix')
    model = Edit()
    engine,result = run(tmp_path, model, lab=Workspace, max_turns=7, bounded_build=False,
        checks={'unit':[sys.executable,'-I','-c',
                        'import pathlib; assert pathlib.Path("answer.txt").read_text()=="prefix pass2 suffix"']})
    assert result['status'] == 'done' and engine.workspace.revision == 1
    assert path.read_text() == 'prefix pass2 suffix'
    assert all(r['replacement_region']['old'] == 'wrong' for r in model.packets)
    assert result['swarm_search'][-1]['operation'] == 'edit'


def test_api_excerpt_is_source_only_and_bounded():
    from src.coding.swarm_context import api_excerpt
    text = ('raise RuntimeError("never import")\nclass Record:\n'
            '    def list_items(self, multiple=False):\n        """Keep all pairs."""\n        return []\n'
            '    def _hidden(self): pass\n')
    snippet = api_excerpt(text,'Find matching pairs in Record','r.list_items()',100)
    assert 'Record.list_items' in snippet and 'Keep all pairs' in snippet
    assert '_hidden' not in snippet and 'RuntimeError' not in snippet and len(snippet.encode()) <= 100
    assert not api_excerpt('invalid python syntax','task','draft')


def test_tool_transfer_requires_exercise_and_never_sends_executable_code(tmp_path):
    from src.coding.project_tools import ProjectTools, digest
    reg = ProjectTools(tmp_path,'session')
    spec = {'name':'double','description':'double a number',
            'code':'function solve(data){return data*2}', 'tests':'[[1,2],[0,0]]'}
    reg.items['double'] = spec
    key = digest(spec)
    reg.events.append({'action':'make_tool','name':'double','sha256':key})
    assert not reg.examples_for_repair()
    reg.events.append({'action':'use_tool','name':'double','sha256':key})
    assert reg.examples_for_repair() == [{'name':'double','id':key[:12],'examples':[[1,2],[0,0]]}]
    spec['code'] += ' '
    assert not reg.examples_for_repair()


@pytest.mark.skipif(not importlib.util.find_spec('quickjs') or not shutil.which(
    'sandbox-exec' if sys.platform == 'darwin' else 'bwrap'), reason='optional sandbox or JS runtime absent')
def test_project_helper_reaches_only_repair_in_next_session(tmp_path):
    from src.runtime import run_context

    class Helper(Script):
        async def __call__(self, messages, schema, effort):
            if _active.get() != 'main':
                return await super().__call__(messages, schema, effort)
            with budget_for(self).reserve(100) as reservation:
                reservation.sent = True
            self.n += 1
            tool, args = next(self.actions)
            if tool == 'finish':
                return schema(action='finish', summary='Checked')
            return schema(action='tool', tool=tool, args=args)

    config = {'planning':'adaptive', 'project_tools':'project', 'learn':False, 'bounded_build':True,
              'swarm_search':'adaptive', 'max_delegates':1, 'max_turns':8,
              'checks':{'unit':[sys.executable,'-I','-c',
                                'import pathlib; assert pathlib.Path("answer.txt").read_text()=="8"']},
              'required_checks':['unit'], 'orchestration':{'enabled':True, 'decision':{'max_calls':0},
              'max_nodes':5, 'max_depth':2, 'max_branches':3, 'local_slots':3,
              'allocation':{'enabled':True, 'max_model_calls':14, 'integration_calls':6, 'consult_after':0}}}
    for i in range(2):
        model = Helper(proposals=('8','6','5'))
        actions = [] if i else [('make_tool',{'name':'twice', 'description':'double a number',
                            'js_body':'return data * 2;', 'examples':[{'input':0,'expected':0},{'input':2,'expected':4}]})]
        model.actions = iter(actions + [('use_tool',{'name':'twice','data':34791}),
                            ('write',{'path':'answer.txt','content':'7' if i else '8'}),
                            ('check',{'name':'unit'}),('finish',{})])
        with run_context.request_scope(f'round-{i}','operator'):
            hitl.set_work_mode('auto')
            result = asyncio.run(CodingHarness(tmp_path, model=model, config=config).run(
                'Create answer.txt containing double of four and check', session_id=str(i)))
        assert result['status'] == 'done' and result['project_tools']['events'][-1]['reused'] == bool(i)
        if not i:
            assert not model.packets and result['project_tools']['saved'] == ['twice']
            (tmp_path/'answer.txt').unlink()
    assert len(model.packets) == 3
    repair, = [p for p in model.packets if 'failure' in p]
    assert repair['untrusted_examples'][0]['examples'] == [[0,0],[2,4]]
    assert all('untrusted_examples' not in p for p in model.packets if p is not repair)
    assert all(s not in json.dumps(model.packets) for s in ('return data', '34791', '69582'))


def test_repair_uses_most_progress_not_shortest_reply(tmp_path):
    class Checked(Lab):
        async def preview_candidate(self, name, path, source):
            if source == 'a':
                return {'ok':False,'output':'NameError: not in scope'}
            if source == 'stronger' and name=='first':
                return {'ok':True}
            return {'ok':source.startswith('pass'), 'output':'1 passed'}

    model = Script(proposals=('a','stronger','cc','pass'))
    _,result=run(tmp_path,model,lab=Checked,checks={'first':['first'],'second':['second']},
                 required_checks=['first','second'],max_turns=1)
    assert model.packets[-1]['draft']=='stronger'
    event, = [e for e in result['swarm_search'] if e['kind']=='repair-parent']
    assert event['checks']==1 and event['actor']=='mind-2'
    assert (tmp_path/'answer.txt').read_text()=='pass'


def test_repair_reallocates_only_on_distinct_errors(tmp_path):
    model=Script(proposals=('a','bb','ccc','d','pass'))
    _,result=run(tmp_path,model)
    assert result['status']=='done'
    assert [p['draft'] for p in model.packets[-2:]]==['a','bb']

    class Same(Lab):
        async def preview_candidate(self, *args):
            return {'ok':False,'output':'repeated error'}

    model=Script(proposals=('a','bb','ccc','d','pass'))
    run(tmp_path/'same',model,lab=Same,max_turns=1)
    assert len(model.packets)==4


def test_local_rank_and_reference_hints():
    from src.coding.swarm_evidence import (
        diagnostic_rank,
        interface_examples,
        python_risks,
        standard_apis,
    )
    assert diagnostic_rank(0,'accuracy 0.81') > diagnostic_rank(0,'accuracy 0.65')
    assert diagnostic_rank(1,'SyntaxError') > diagnostic_rank(0,'99 passed')
    assert not python_risks('bad syntax!', 'parse')
    assert not python_risks('x = s.isdigit()', 'parse any decimal characters')
    assert python_risks('x = s.isdigit()', 'ASCII numbers')
    assert python_risks('return "&".join(args)', 'format a URL')
    assert not python_risks('return urlencode(args)', 'format a URL')
    assert 'csv.reader' in standard_apis('Read CSV input')
    assert 'urlencode' not in standard_apis('Write an async generator')
    assert 'assert' in interface_examples('import x\nassert foo(1)==2')
    assert 'secret' not in interface_examples("key='secret'\nassert 1")


def test_crossovers_are_structural_and_limited():
    from src.coding.swarm_evidence import crossovers
    root='def left(x): return x\ndef right(y): return 0\n'
    peer='def left(x): return 0\ndef right(y): return y\n'
    rows=list(crossovers([('a',root),('b',peer)]))
    assert len(rows)==2
    assert ('a','b','def left(x): return x\ndef right(y): return y\n') in rows
    assert not list(crossovers([('a',root),('b','def right(y,z): return z\n')]))
    assert not list(crossovers([('a',root),('b','@other\ndef right(y): return 3\n')]))
    assert not list(crossovers([('a',root),('b',peer)],limit=0))


def test_lean_search_does_not_copy_proofs_or_commands():
    from src.coding.swarm_evidence import (
        indent_proof,
        lean_body,
        lean_focus,
        lean_prefix,
        lean_tactics,
    )
    library='theorem auxiliary (v : Nat) : marker v := by\n  secret_tactic\n\ntheorem other : True := by trivial\n'
    goal='Lean theorem exampleGoal (n : Nat) : marker n := by'
    focused=lean_focus(library,goal)
    assert 'auxiliary' in focused and 'secret_tactic' not in focused
    rules=list(lean_tactics(focused+'\nlemma harmful; command\n'))
    assert len(rules)==2 and all('auxiliary' in rule and 'harmful' not in rule for rule in rules)
    assert lean_body('Give the tactic body in '+goal,'part.txt',False)
    assert not lean_body(goal,'main.lean',False)
    assert not lean_body('Give the tactic body in '+goal,'part.txt',True)
    assert indent_proof('apply h\n  exact a') == '  apply h\n    exact a\n'
    assert lean_prefix(library) is None
    assert lean_prefix('theorem goal : True := by\n  wrong\n')=='theorem goal : True := by\n'
    assert lean_prefix('theorem goal : True := by\n  wrong\n#check True\n') is None


def test_local_proof_short_circuits_only_after_preview(tmp_path):
    class ProofLab(Lab):
        async def preview_candidate(self, name, path, source):
            return {'ok':'solve_by_elim' in source and 'transport' in source,'output':'failed'}

    (tmp_path/'Library.lean').write_text('theorem transport (x : Nat) : property x := by\n  done\n')
    config={'checks':{'unit':['unit']},'required_checks':['unit'], 'max_turns':1, 'swarm_search':'adaptive',
            'planning':'adaptive','bounded_build':True,'orchestration':{'enabled':True,
            'decision':{'max_calls':0},'allocation':{'enabled':True,'max_model_calls':10,'integration_calls':4}}}
    model=Script()
    engine=CodingHarness(tmp_path,model=model,config=config,workspace_factory=ProofLab)
    result=asyncio.run(engine.run('Create answer.txt containing just the tactic body for Lean using Library.lean. '
                                  'theorem goal (x : Nat) : property x := by'))
    assert not model.packets and not engine.workspace.passed
    assert 'solve_by_elim' in (tmp_path/'answer.txt').read_text()
    assert any(e['kind']=='local-proof' for e in result['swarm_search'])


def test_integrated_crossover_fixes_complementary_failures(tmp_path):
    class Composer(Script):
        async def __call__(self, messages, schema, effort):
            main = _active.get()=='main'
            action=await super().__call__(messages,schema,effort)
            if main and self.n==1:
                action.args['path']='answer.py'
            return action

    root='def left(x): return x\ndef right(y): return 0\n'
    peer='def left(x): return 0\ndef right(y): return y\n'
    config={'checks':{'unit':[sys.executable,'-I','-c',
                 'import runpy; a=runpy.run_path("answer.py"); assert a["left"](3)==3 and a["right"](2)==2']},
            'required_checks':['unit'],'max_turns':5,'swarm_search':'adaptive','planning':'adaptive',
            'bounded_build':True,'orchestration':{'enabled':True,'local_slots':3,
            'decision':{'max_calls':0},'allocation':{'enabled':True,'max_model_calls':12,'integration_calls':5}}}
    model=Composer(original=root, proposals=(peer,root,peer))
    engine=CodingHarness(tmp_path,model=model,config=config)
    result=asyncio.run(engine.run('Create answer.py implementing left and right, check unit'))
    assert result['status']=='done' and result['checks_passed']==['unit']
    assert len(model.packets)==3
    assert any(e['kind']=='crossover' for e in result['swarm_search'])
    assert (tmp_path/'answer.py').read_text()=='def left(x): return x\ndef right(y): return y\n'


def test_qualified_lemma_rules_and_call_shapes():
    from src.coding.swarm_evidence import lean_applications, lean_tactics

    decls = """theorem Group.Inner.forward {T : Type} (x y : T)
    (h : x = y) : y = x
theorem Group.bad; foo : True
theorem Z..cmd : True
lemma Bad.break#eval x
theorem Simple (n : Nat) : n = n
lemma A.foo (x : Nat) (f : (Nat → Nat)) : True"""
    rules = list(lean_tactics(decls))
    assert len(rules) == 2
    for rule in rules:
        assert 'Group.Inner.forward, Simple, A.foo]' in rule
        assert 'bad' not in rule and 'cmd' not in rule and 'Bad' not in rule
    calls = lean_applications(decls)
    assert 'Group.Inner.forward x y h' in calls and 'T x y' not in calls
    assert 'A.foo x f' in calls and len(calls.encode()) <= 600
    assert not lean_applications('lemma Bad.foo (x : Nat) (f : (Nat → Nat) : True')
    assert not lean_applications('lemma Plain (x : Nat) : True')


def test_contract_lint_for_aliasing_and_integer_conversion():
    from src.coding.swarm_evidence import python_risks

    task = 'Return a new collection and clamp to cap.'
    notes = python_risks('def f(a):\n if not a: return a\n return float(int(a[0]))', task)
    assert len(notes) == 2
    assert not python_risks('def f(a): return list(a)', task)
    assert not python_risks('def f(a): return a', 'Return the original reference.')


def test_evolved_serial_stops_and_preserves_live_gate(tmp_path):
    model = Script(proposals=('wrong', 'pass-second'))
    _, result = run(tmp_path, model, backend='openrouter',
                    swarm_policy='evolved')
    assert result['status']=='done'
    assert len(model.packets)==2
    assert 'draft' in model.packets[0] and 'draft' not in model.packets[1]
    assert result['checks_passed']==['unit']
    assert [r['roles'] for r in result['swarm_search'] if r['kind']=='policy-step'
            and r['action']=='delegate']==[['repair'],['implement']]
