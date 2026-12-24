"""No inference. Scripted actors, real bounded archive, executable answer checks."""
import asyncio
import copy
from itertools import product
import json
from pathlib import Path

import pytest

from experiments.draft_retention import replay
from src.coding.continuation import ContinuationContext
from src.coding.draft_index import append_draft, retain, shape_hint
from src.coding.harness import CodingHarness, Workspace
from src.runtime import hitl


def test_format_hint_has_no_access_to_truth():
    task = 'Return JSON with value (integer) and why (string).'
    assert shape_hint(task, '{"value":999,"why":"guessed"}')
    assert not shape_hint('Give an explanation', '{"value":4}')
    for bad in ['[]', '{}', '{"value":false,"why":"x"}', '{"value":2,"why":null}',
                '{"value":3,"why":"a","value":4}', '{"value":3,"why":"a","y":NaN}']:
        assert not shape_hint(task, bad)


def test_fifo_admission_and_one_pointer_with_repetition():
    # Match the independent replay implementation, even after eviction/reinsertion.
    for n in range(1, 8):
        for word in product(range(3), repeat=n):
            active = []
            fifo = []
            for i, v in enumerate(word):
                item = dict(sha256=v, checks_at_attempt=[], shape_match=v==2, pos=i)
                active = append_draft(active, item, capacity=2)
                if v not in [r['sha256'] for r in fifo]:
                    fifo = [*fifo, item][-2:]
                assert active[-2:] == fifo and len(active) <= 3
                for k in (1, 2):
                    visible = retain(active, k)
                    assert len(visible) <= k
                    assert not any(x['shape_match'] for x in fifo[-k:]) or visible == fifo[-k:]
                    assert any(x['shape_match'] for x in visible) == (2 in word[:i+1])


def test_archive_anchor_survives_reload_without_changing_acceptance(tmp_path):
    ws = Workspace(tmp_path, tmp_path/'.sea')
    ctx = ContinuationContext(ws)
    task = 'Return JSON with total (integer).'
    ctx.remember_draft('{"total":7}', 0, [], request=task)
    for i in range(12):
        ctx.remember_draft(f'wrong shape {i}', 0, [], request=task)
    resumed = ContinuationContext(ws)
    resumed.recover_drafts(ctx.drafts, 0)
    assert len(resumed.drafts) == 9
    assert [r['context_id'] for r in resumed.draft_refs(0)] == [1, 12, 13]
    assert not ws.passed and not resumed.draft_refs(1)
    ws.revision += 1
    assert not resumed.draft_refs(0)
    ws._scratch.cleanup()


def test_runtime_equals_label_blind_reference_on_all_archive_prefixes():
    data = json.loads((replay.ROOT/'events.json').read_text())
    replay.verify(data)
    for run in data['runs']:
        active, blind = [], []
        for i, event in enumerate(run['events']):
            blind.append({'id':event['id'], 'form':event['form']})
            active = append_draft(active, dict(sha256=event['id'], checks_at_attempt=[],
                                          shape_match=event['form']=='match', pos=i))
            for k in (1,2,3,8):
                idx = [x['pos'] for x in retain(active,k)]
                assert idx == replay.choose(blind,k,'shape')
                base = replay.choose(blind,k,'fifo')
                assert len(base) == len(idx)
                if any(run['events'][j]['hit'] for j in base):
                    assert idx == base
    broken = copy.deepcopy(data)
    event = next(e for r in broken['runs'] for e in r['events'] if e['hit'])
    event['hit'] = False
    with pytest.raises(ValueError,match='Independent'):
        replay.verify(broken)


class Fixture:
    def __init__(self, value=3, approve=True):
        self.value, self.approve = value, approve
        self.calls = []

    async def __call__(self, messages, schema, effort):
        packet = json.loads(messages[-1]['content'])
        name = schema.__name__
        self.calls.append(name)
        if name == 'TaskContract':
            return schema.model_validate({'requirements':[{'id':'r1','text':'Compute sum','validation':'model_evidence'}],
                'domains':['mathematics'], 'response_format':'json', 'response_keys':['value']})
        if name == 'AnswerProgram':
            assert 'candidate_answer' not in packet and 'working_memory' not in packet
            return schema.model_validate({'code':'total=sum([1,2])','outputs':{'value':'total'},'limitation':'Sum only'})
        if name == 'ReviewSchema':
            eid = packet['active_verification'][0]['id']
            return schema.model_validate({'aligned':True, 'ready':self.approve, 'issues':[] if self.approve else ['Missing'],
                'criteria':{'r1':{'status':'supported' if self.approve else 'missing','evidence':[eid]}},
                'next_mode':'verify'})
        return schema.model_validate({'action':'finish','summary':{'value':self.value}})


def config(limit):
    return {'planning':'adaptive','max_turns':1, 'learn':False, 'checks':{},
            'orchestration':{'enabled':True, 'same_model':True,'auto_domains':True, 'observer':False,
                'critic':{'enabled':True,'answer_verification':True,'active':True,'max_calls':limit,
                          'resolve_answer_conflicts':False}}}


def interrupted(tmp_path, monkeypatch, value=3):
    monkeypatch.setattr(hitl, '_work_mode', {'':'auto'})
    model = Fixture(value)
    first = asyncio.run(CodingHarness(tmp_path,model=model,config=config(2)).run(
        'Compute 1+2. Return JSON with value (integer).'))
    assert first['status'] == 'paused' and 'AnswerProgram' not in model.calls
    assert first['completion']['verification_pending'], first['final_answer']
    return Path(first['checkpoint'])


@pytest.mark.parametrize('value,approve,success', [(3,True,True), (4,True,False), (3,False,False)])
def test_retry_requires_new_check_and_new_review(tmp_path, monkeypatch, value, approve, success):
    path = interrupted(tmp_path,monkeypatch,value)
    model = Fixture(approve=approve)
    result = asyncio.run(CodingHarness(tmp_path,model=model,config=config(2)).run('', resume=True))
    assert result['completion']['verification_retried']
    assert model.calls == (['AnswerProgram', 'ReviewSchema'] if value == 3 else ['AnswerProgram'])
    assert (result['status']=='done') is success, result['final_answer']
    assert json.loads((path.parent/'decisions.jsonl').read_text().splitlines()[-1])['origin']=='verification_retry'
    assert not result['completion']['verification_pending']


@pytest.mark.parametrize('change',['steer','tamper','source','scope','disabled'])
def test_no_replay_after_change(tmp_path, monkeypatch, change):
    path = interrupted(tmp_path,monkeypatch)
    saved = json.loads(path.read_text())
    cfg = config(1)
    if change == 'tamper':
        seq = saved['pending_review']['context_id']
        (path.parent/'context-archive'/'main'/f'{seq}.json').write_text('{}')
    if change == 'source':
        (tmp_path/'new.txt').write_text('external change')
    if change == 'scope':
        saved['pending_review']['scope'] = 'mismatch'
        path.write_text(json.dumps(saved))
    if change == 'disabled':
        cfg['orchestration']['critic']['enabled'] = False
    model = Fixture(17)
    task = 'Answer a different question. Return JSON with value (integer).' if change=='steer' else ''
    result = asyncio.run(CodingHarness(tmp_path,model=model,config=cfg).run(task, resume=True))
    assert not result['completion']['verification_retried']
    assert 'ScopedTurn' in model.calls and 'AnswerProgram' not in model.calls


def test_reviewer_vote_without_current_binding_cannot_complete(tmp_path, monkeypatch):
    from src.coding.orchestration import Orchestrator
    interrupted(tmp_path,monkeypatch)

    async def vote(*args):
        return {'ready':True}

    monkeypatch.setattr(Orchestrator,'assess',vote)
    model = Fixture()
    result = asyncio.run(CodingHarness(tmp_path,model=model,config=config(2)).run('', resume=True))
    assert result['status']=='paused' and not model.calls
    assert result['completion']['verification_retried']
    assert result['completion']['state']=='verification_unavailable'


def test_only_host_can_report_budget_stop():
    from src.coding.critic import Assessment
    raw = Assessment.budget_stop('budget exhausted')
    assert raw._budget_stop and not raw.ready
    assert '_budget_stop' not in raw.model_dump()
    assert not Assessment.model_validate(raw.model_dump())._budget_stop


def test_resubmission_once_and_only_after_explicit_resume(tmp_path, monkeypatch):
    interrupted(tmp_path,monkeypatch)
    model = Fixture()
    retry = config(1)
    retry['max_turns'] = 5
    result = asyncio.run(CodingHarness(tmp_path,model=model,config=retry).run('', resume=True))
    assert result['status']=='paused' and result['completion']['verification_retried']
    assert not model.calls and result['completion']['verification_pending']
    assert not result['checks_passed']


def test_resumed_retry_restores_actor_after_rejection(tmp_path, monkeypatch):
    interrupted(tmp_path,monkeypatch,4)
    model = Fixture(3)
    retry = config(4)
    retry['max_turns'] = 2
    result = asyncio.run(CodingHarness(tmp_path,model=model,config=retry).run('', resume=True))
    assert result['status']=='done' and json.loads(result['final_answer']) == {'value':3}
    assert model.calls == ['AnswerProgram','ScopedTurn','ReviewSchema']


def test_published_results_match_replay():
    output = replay.analyze(json.loads((replay.ROOT/'events.json').read_text()))
    assert json.dumps(output, sort_keys=True, indent=2)+'\n' == (replay.ROOT/'results.json').read_text()
    assert output['groups']['clean']['gain_3'] == 0


def test_paired_trial_audit_rejects_duplicate_and_false_verdicts():
    data = json.loads((replay.ROOT/'events.json').read_text())
    report = json.loads((replay.ROOT/'paired.json').read_text())
    replay.check_pairs(data, report)
    rows = report['observations']
    saved = rows[0]
    rows[0] = rows[1]
    with pytest.raises(ValueError, match='duplicate'):
        replay.check_pairs(data, report)
    rows[0] = saved
    wrong = next(r for r in rows if 'paused' in r['arms']['retry'])
    calls = wrong['arms']['retry']
    calls['done'] = calls.pop('paused')
    with pytest.raises(ValueError, match='verdict'):
        replay.check_pairs(data, report)
