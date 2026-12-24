"""Adaptive effort is an admission decision, independent of model self-assessments."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from src.coding.budget import TokenBudget
from src.coding.effort import EffortPolicy
from src.coding.terminal import DeveloperConsole


def controller(limit=4):
    model = SimpleNamespace(reasoning_supported=True, cost=0, reserved=0)
    supervisor = SimpleNamespace(agents={k:dict(actions=[]) for k in ('main','a','b','c','d')},
                                 event=lambda *a,**kw:None)
    harness = SimpleNamespace(supervisor=supervisor, token_budget=TokenBudget(100000),
                             model=model, control=SimpleNamespace(version=lambda k:0, expired=lambda:False),
                             config=dict(dynamic_reasoning=dict(max_high_turns=limit)))
    harness.token_budget.protect(model,calls=16,main=8,tokens=20000,usd=.008)
    return EffortPolicy(harness)


def test_tickets_shared_and_protected():
    p = controller()
    def choose(actor):
        return p.choose(actor,'reason',{},manual='auto',failures=2)
    assert [choose(a) for a in ('a','b','c','d','main')] == ['high']*3+['medium','high']
    assert choose('main') == 'medium'
    assert p.snapshot()['automatic_high'] == 4


def test_cooldown_does_not_refresh_on_switch_or_unrelated_read():
    p = controller()
    packet = dict(active_failure=dict(status='observed_failure',evidence_id='9'))
    assert p.choose('a','reason',packet,manual=None,failures=2) == 'high'
    p.harness.supervisor.agents['a']['actions'].append(dict(tool='read',ok=True,evidence='10'))
    assert p.choose('a','review',packet,manual='auto',failures=2) == 'medium'
    assert p.choose('a','reason',packet,manual='auto',failures=2) == 'medium'
    packet['active_failure']['evidence_id']='11'
    assert p.choose('a','reason',packet,manual='auto',failures=2) == 'high'


def test_explicit_control_and_pressure():
    p = controller(0)
    assert p.choose('main','reason',{},manual='auto',profile='high') == 'medium'
    p.harness.token_budget.spent = 90000
    assert p.choose('main','plan',{},manual='auto') == 'low'
    assert p.last['main']['reason'] == 'budget'
    assert p.choose('main','plan',{},manual='high') == 'high'
    assert p.high_used == 0
    p.harness.token_budget.spent = 0
    p.harness.model.reasoning_supported=False
    assert p.choose('a','reason',{},manual=None) == 'low'
    assert p.last['a']['reason']=='unsupported'
    p.harness.model.reasoning_supported=True
    p.harness.config.update(backend='openrouter',max_cost_usd=.1)
    p.harness.model.cost=.07
    assert p.choose('a','reason',{},manual=None) == 'low'
    assert p.choose('main','reason',{},manual=None) == 'medium'
    p.harness.token_budget.aux_calls=6
    assert p.choose('a','reason',{},manual=None) == 'low'
    with pytest.raises(ValueError):
        controller(-1)


def test_failure_without_intervening_edit_is_not_new_evidence():
    p=controller()
    check = dict(tool='check',ok=False,signature='unit')
    p.harness.supervisor.agents['main']['actions']=[check,check]
    packet = dict(active_failure=dict(status='observed_failure',tool='check',evidence_id='8'))
    assert p.choose('main','repair',packet,manual=None)=='medium'
    assert p.choose('a','review',packet,manual=None,diagnosis=True)=='low'
    assert p.choose('b','reason',{},manual='auto')=='medium'
    assert p.choose('c','inspect',{},manual='auto')=='low'
    assert p.choose('c','inspect',dict(verified=True),manual='auto',profile='high')=='low'


def test_console_status_and_return_to_auto(capsys):
    c = object.__new__(DeveloperConsole)
    c.control = SimpleNamespace(reasoning=None)
    c.active = None
    c.harness = SimpleNamespace(effort_policy=controller())
    for name in ('high','auto'):
        asyncio.run(c.line('/reasoning '+name))
        assert c.control.reasoning == name
    asyncio.run(c.line('/reasoning'))
    output=json.loads(capsys.readouterr().out)
    assert output['requested']=='auto' and output['automatic_high']==0


def test_short_binary_reasoning_window_returns_space_for_action():
    p = controller()
    p.harness.config.update(backend='openrouter',max_output_tokens=1700)
    packet = dict(active_failure=dict(status='observed_failure',tool='check',evidence_id='9'))
    assert p.choose('main','repair',packet,manual='auto') == 'medium'
    assert p.choose('main','repair',packet,manual='auto') == 'low'
    assert p.last['main']['reason'] == 'action_room'
    assert p.choose('main','repair',packet,manual='medium') == 'medium'
    packet['active_failure']['evidence_id'] = '12'
    assert p.choose('main','repair',packet,manual='auto') == 'medium'


def test_single_downshift_is_budgeted_and_never_uses_partial_tool(tmp_path):
    from src.coding.harness import CodingHarness
    from src.coding.model import OutputBudgetExceeded
    from src.coding.budget import budget_for

    class Model:
        def __init__(self):
            self.levels = []

        def usage(self):
            return dict(tokens=100*len(self.levels),calls=len(self.levels))

        async def __call__(self, messages, schema, effort):
            with budget_for(self).reserve(100) as reservation:
                reservation.sent = True
            self.levels.append(effort)
            if len(self.levels) == 1:
                return schema.model_validate(dict(action='plan',plan=['inspect']))
            if len(self.levels) == 2:
                return schema.model_validate(dict(action='tool',tool='read',args={'path':'missing.py'}))
            if len(self.levels) == 3:
                raise OutputBudgetExceeded(dict(reasoning_tokens=1500,reasoning_config=dict(enabled=True)),
                    '{"action":"tool","tool":"write","args":{"path":"forbidden","content":"bad"}}')
            assert 'forbidden' not in str(messages)
            return schema.model_validate(dict(action='finish',summary='No file'))

    model = Model()
    engine = CodingHarness(tmp_path,model=model,config=dict(max_turns=4,checks={},
        orchestration=dict(enabled=True,decision=dict(max_calls=0),
                           allocation=dict(enabled=True,max_model_calls=8,integration_calls=4))))
    result = asyncio.run(engine.run('inspect the directory'))
    assert model.levels[-2:] == ['medium','low']
    assert len(model.levels)==4 and result['token_budget']['main_calls']==4
    assert result['reasoning_policy']['truncated_actors']==['main']
    assert not (tmp_path/'forbidden').exists()


def test_never_retry_manual_unsupported_or_repeated_truncation():
    from src.coding.model import OutputBudgetExceeded
    exc = OutputBudgetExceeded(dict(reasoning_tokens=1450,reasoning_config=dict(enabled=True)))
    p = controller()
    p.choose('main','reason',{},manual='medium')
    assert not p.downshift('main',exc,1)
    p.choose('main','reason',{},manual='auto')
    p.harness.model.reasoning_meta = dict(mandatory=True)
    assert not p.downshift('main',exc,1)
    p.harness.model.reasoning_meta = {}
    assert not p.downshift('main',OutputBudgetExceeded({'reasoning_tokens':0}),1)
    assert not p.downshift('main',exc,0)
    assert p.downshift('main',exc,1)
    assert not p.downshift('b',exc,1)
    assert p.choose('main','reason',{},manual='auto')=='low'
    assert p.choose('main','reason',{},manual='high')=='high'
