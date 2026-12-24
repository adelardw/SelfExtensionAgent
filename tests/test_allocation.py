"""Admission and integration all the way through CodingHarness.run, without any API."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from src.coding.allocation import Evidence, Experience, Policy
from src.coding.budget import (BudgetExceeded, TokenBudget, budget_for, integration_scope,
                               integration_usd, token_scope, worker_scope)
from src.coding.harness import CodingHarness, Workspace
from src.coding.supervisor import _active
from src.runtime import hitl


def test_competing_descendants_cannot_consume_main_calls():
    async def scenario():
        engine = object()
        with token_scope(1000) as b:
            b.protect(engine, calls=16, main=10, tokens=300, usd=.01)
            async def child():
                with worker_scope(1):
                    assert integration_usd(engine) == .01
                    try:
                        with b.reserve(10) as r:
                            r.sent = True
                            await asyncio.sleep(0)
                    except BudgetExceeded:
                        return False
                    return True
            results = await asyncio.gather(*(child() for _ in range(24)))
            assert sum(results) == 6 and b.spent == 60 and b.auxiliary_left == 0
            with token_scope(2000) as nested:
                nested.protect(engine, calls=99, main=1, tokens=0, usd=0)
                with pytest.raises(BudgetExceeded):
                    nested.reserve(1)
            with integration_scope():
                assert integration_usd(engine) == 0
                for _ in range(10):
                    with b.reserve(90) as r:
                        r.sent = True
                with pytest.raises(BudgetExceeded):
                    b.reserve(1)
            assert b.main_calls == 10 and b.aux_calls == 6 and b.reserved == 0
    asyncio.run(scenario())


def test_late_auxiliary_call_and_token_floor():
    with token_scope(120) as b:
        b.protect(object(), calls=8, main=4, tokens=30, usd=0)
        with pytest.raises(BudgetExceeded):
            b.reserve(91)
        assert b.aux_calls == 0
        with integration_scope():
            for _ in range(5):
                with b.reserve(1):
                    pass
        with pytest.raises(BudgetExceeded):
            b.reserve(1)
        assert b.auxiliary_left == 0


def test_capability_is_scoped_deduplicated_and_contains_no_prompts(tmp_path):
    ws = SimpleNamespace(directory=tmp_path/'task')
    cfg = dict(model='tiny', backend='openrouter')
    policy = dict(max_model_calls=16, integration_calls=10)
    task = 'unique content for a proof'
    e = Experience(ws, cfg, policy, task)
    assert e.sample.solo == .5
    e.record_solo(task, True)
    e.record_solo(task, False)
    assert task not in e.path.read_text()
    assert Experience(ws, cfg, policy, task).sample == Evidence(1,1)
    for change in (dict(model='other'), dict(learn=False), dict(max_total_tokens=4)):
        assert Experience(ws, cfg|change, policy, task).sample == Evidence()
    assert Experience(ws, cfg, policy, 'classifier').sample == Evidence()
    assert Evidence(wins=2, losses=1, pairs=6).gain == .1
    with pytest.raises(ValueError):
        Evidence(wins=3, pairs=2)
    calibrated = dict(cfg, **policy, consult_after=2, families={'proof':dict(wins=1, losses=4, pairs=8)})
    policy['calibration'] = calibrated
    assert Experience(ws, cfg, policy, task).sample.gain < 0
    assert Experience(ws, cfg, policy|dict(consult_after=1), task).sample.pairs == 0


def test_pricing_distinguishes_independent_work_and_competence():
    node = SimpleNamespace(task='fix', id='main', needs_followup=False, depth=0, memory=SimpleNamespace(plan=[]))
    owner = SimpleNamespace(
        model=object(), config=dict(max_branches=5), parent_reserve=20000, parent_usd=0,
        harness=SimpleNamespace(config={}, token_budget=TokenBudget(120000)),
        supervisor=SimpleNamespace(agents={'main':dict(actions=[])}),
        control=SimpleNamespace(execution='auto'),
        scheduler=SimpleNamespace(nodes={'main':node}, remaining=10),
        ws=SimpleNamespace(passed=set(),attention=SimpleNamespace(pending=lambda: [])),
        branches=SimpleNamespace(pending=lambda: []))
    policy = Policy(owner, dict(max_model_calls=16,integration_calls=10))
    assert policy.plan(node)['width'] == 0
    node.task = 'Inspect a.py b.py c.py d.py'
    assert policy.plan(node)['width'] == 3
    policy.experience = SimpleNamespace(sample=Evidence(60,60))
    policy.experience.family = 'general'
    assert policy.plan(node)['width'] == 0
    owner.supervisor.agents['main']['actions'] = [dict(tool='check',ok=False)]*2
    node.task = 'fix'
    policy.experience.sample = Evidence(0,8,wins=0,losses=4,pairs=5)
    assert policy.plan(node)['width'] == 0
    policy.experience.sample = Evidence(0,8,wins=4,losses=0,pairs=5)
    assert policy.plan(node)['width'] == 1
    node.memory.plan = ['inspect', 'repair', 'test', 'finish']
    assert policy.plan(node)['width'] == 1
    owner.control.execution = 'plan'
    assert policy.plan(node)['width'] == 0
    owner.control.execution = 'auto'
    policy.budget.spent = 99999
    assert policy.plan(node)['width'] == 0


class Checked(Workspace):
    async def overview(self):
        return {'paths':['value.txt']}

    async def snapshot_check(self, name, network=False):
        return dict(ok=self.path('value.txt').read_text() == '3',output='expected 3')


class Script:
    def __init__(self):
        self.packets = []
        self.workers = []
        self.levels = []
        self.steps = iter([('write',dict(path='value.txt',content='1')), ('check',dict(name='unit')),
                           ('edit',dict(path='value.txt',old='1',new='2')), ('check',dict(name='unit')),
                           ('edit',dict(path='value.txt',old='2',new='3')), ('check',dict(name='unit'))])

    def usage(self):
        return dict(tokens=0, calls=len(self.packets)+len(self.workers))

    async def __call__(self, messages, schema, effort):
        packet = json.loads(messages[-1]['content'])
        with budget_for(self).reserve(100) as reservation:
            reservation.sent = True
        if _active.get() != 'main':
            self.workers.append(packet)
            assert not any(b['properties']['action']['const'] == 'delegate'
                           for b in schema.model_json_schema()['oneOf'])
            return schema.model_validate(dict(action='finish',summary='testable finding'))
        self.packets.append(packet)
        self.levels.append(effort)
        step = next(self.steps,None)
        if not step:
            return schema.model_validate(dict(action='finish',summary='verified'))
        return schema.model_validate(dict(action='tool',tool=step[0],args=step[1]))


@pytest.mark.parametrize('enabled, paired, expected', [
    (True, None, False), (False, None, False), (True, True, True), (True, False, False)])
def test_failure_advice_is_optional_invalidated_and_accounted(tmp_path, monkeypatch, enabled, paired, expected):
    monkeypatch.setattr(hitl, '_work_mode', {'':'auto'})
    model = Script()
    config = dict(model='tiny', checks={'unit':['unit']}, required_checks=['unit'],
                  planning='adaptive', max_turns=16, max_delegates=int(enabled),
                  orchestration=dict(enabled=True, decision={'max_calls':0}, max_nodes=5,
                                     allocation=dict(enabled=True,max_model_calls=16,integration_calls=10)))
    if paired is not None:
        config['orchestration']['allocation']['calibration'] = dict(
            model='tiny', max_turns=16, max_model_calls=16, integration_calls=10, consult_after=2,
            families={'general':dict(pairs=10, wins=7 if paired else 0, losses=1)})
    harness = CodingHarness(tmp_path, model=model, workspace_factory=Checked, config=config)
    result = asyncio.run(harness.run('Create value.txt'))
    assert result['status'] == 'done' and result['checks_passed'] == ['unit']
    assert len(model.workers) == int(expected)
    assert result['token_budget']['main_calls'] == 7
    assert model.levels == ['low','low','medium','low','high','low','low']
    assert result['reasoning_policy']['automatic_high'] == 1
    assert result['token_budget']['auxiliary_calls'] == int(expected)
    visible = [i for i,p in enumerate(model.packets) if 'testable finding' in json.dumps(p)]
    assert visible == ([4] if expected else [])
    if expected:
        assert 'expected 3' in model.workers[0]['task']
        assert not (tmp_path/'.sea/coding/capabilities.json').exists()
    else:
        assert (tmp_path/'.sea/coding/capabilities.json').exists()


def test_multiple_roles_only_after_observation(tmp_path, monkeypatch):
    monkeypatch.setattr(hitl, '_work_mode', {'':'auto'})
    for file in ('api.py', 'data.py', 'model.py', 'test.py'):
        (tmp_path/file).write_text('pass\n')

    class Team(Script):
        async def __call__(self, messages, schema, effort):
            with budget_for(self).reserve(100) as reservation:
                reservation.sent = True
            if _active.get() != 'main':
                self.workers.append(_active.get())
                self.levels.append(effort)
                await asyncio.sleep(0)
                return schema.model_validate(dict(action='finish',summary='observed'))
            packet = json.loads(messages[-1]['content'])
            self.packets.append(packet)
            if len(self.packets) == 1:
                return schema.model_validate(dict(action='tool',tool='read',args={'path':'api.py'}))
            if len(self.packets) == 2:
                return schema.model_validate(dict(action='delegate',task='Different sources',
                    branches=[dict(mode=m,task='Read '+f) for m,f in zip(
                              ('inspect','reason','review','research'),
                              ('api.py','data.py','model.py','test.py'))]))
            return schema.model_validate(dict(action='finish',summary='observed'))

    model = Team()
    cfg = dict(model='tiny', planning='adaptive', max_turns=8, max_delegates=1,
               orchestration=dict(enabled=True, decision={'max_calls':0}, max_nodes=8,
                                  local_slots=3, max_branches=4,
                                  allocation=dict(enabled=True,max_model_calls=16,integration_calls=10)))
    harness = CodingHarness(tmp_path, model=model, workspace_factory=Checked, config=cfg)
    result = asyncio.run(harness.run('Inspect api.py data.py model.py test.py'))
    assert len(set(model.workers)) == 3
    assert sorted(model.levels) == ['low','medium','medium']
    assert model.packets[0]['delegation_gate']['max_team'] == 0
    assert model.packets[1]['delegation_gate']['max_team'] == 3
    assert result['allocation']['width'] == 0
    assert result['token_budget']['auxiliary_calls'] == 3
    assert not (tmp_path/'.sea/coding/capabilities.json').exists()


def test_advisory_lifetime():
    owner = SimpleNamespace(model=object(), parent_reserve=200, parent_usd=0,
                            harness=SimpleNamespace(config={}, token_budget=TokenBudget(1000)),
                            control=SimpleNamespace(version=lambda:0), ws=SimpleNamespace(revision=0))
    policy = Policy(owner, dict(max_model_calls=12,integration_calls=6))
    policy.advisers['child'] = policy.epoch()
    assert policy.current('child') and not policy.current('restored')
    policy.budget.main_calls += 1
    assert not policy.current('child')
    policy.advisers['child'] = policy.epoch()
    owner.control.version = lambda:1
    assert not policy.current('child')
