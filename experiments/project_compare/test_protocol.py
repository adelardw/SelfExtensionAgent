"""Offline checks for the recorded study and the action schema. No inference."""
import json

import pytest

from src.coding.harness import Turn
from src.coding.native_tools import compile_tools
from src.coding.orchestration import scoped_schema
from . import run, analysis, diagnostic, corrected, evaluate
from .audit_all import STUDIES, inspect_trace
from .projects import BASE, CASES, Project, digest

def names(schema):
    return [t['function']['name'] for t in compile_tools(schema)]

def test_fallback_does_not_destroy_tool_enums():
    schema=scoped_schema(Turn,{'read','edit','check'},False,False,
                         blocked_actions={'finish'},registered_checks=['public'])
    assert not names(diagnostic.menu(schema,{'finish'}))  # Frozen defect
    assert names(corrected.menu(schema,{'finish'}))==names(schema)
    assert names(corrected.menu(schema,{'check','forbidden'}))==['check']
    assert 'finish' not in names(schema)
    assert all(t['function']['parameters']['properties']['name']['enum']==['public']
               for t in compile_tools(corrected.menu(schema,{'check'})))

def test_advisory_report_keeps_legal_schema():
    s=scoped_schema(Turn,{'read'},False,False,worker=True)
    spec=compile_tools(corrected.menu(s,{'finish'}))[0]['function']['parameters']
    assert 'return_to' not in spec['properties'] and 'summary' in spec['required']
    assert 'return_to' in compile_tools(s)[-1]['function']['parameters']['properties']

def test_assignment_order_and_budget():
    plan=list(run.plan())
    assert len(plan)==54==len(set(plan))
    for rep in (0,1):
        for domain in ('swe','math','ml'):
            projects=json.loads((BASE/'manifest.json').read_text())['projects']
            rows=[r for r in plan if r[1]==rep and projects[r[0]]['domain']==domain]
            for i in range(3):
                assert set(r[2] for r in rows[i::3])==set(run.ARMS)
    for arm in run.ARMS:
        for config in (run.settings(arm),diagnostic.settings(arm)):
            for name in ('max_cost_usd','max_total_tokens','max_wall_seconds','max_turns',
                         'model','provider_only','temperature','max_output_tokens'):
                assert config[name]==run.COMMON[name]

def test_recheck_without_edit():
    r={'trace':[['main','check',False],['main','edit',False],['main','check',False],
                ['main','edit',True],['main','check',True]]}
    assert inspect_trace(r)==dict(checks=3,repairs=2,edited=1,rechecked_unchanged=1,recovered=1)

def test_reject_invalid_submissions():
    lean=Project('transfer','math','','','')
    for candidate in ('','  sorry','  admit','  axiom trusted : False','  rfl\nend Transfer','  #eval 0'):
        assert evaluate.validate(lean,candidate)
    ml=Project('iris','ml','','','')
    for candidate in ('import os','exec(x)','open("features.npz")','import sklearn'):
        assert evaluate.validate(ml,candidate)

def test_sign_flip_is_at_task_level():
    rows=[dict(case=c,rep=i,arm=a,accepted=(a=='adaptive')) for c,i,a in run.plan()]
    assert analysis.compare(rows,'solo')['p']==2/(2**len(CASES))
    with pytest.raises(ValueError):
        analysis.summarize(rows[:-1]+rows[:1])

@pytest.mark.parametrize('name',STUDIES)
def test_preserved_runs(name):
    folder,_=STUDIES[name]
    report=json.loads((folder/'report.json').read_text())
    manifest=(folder/'manifest.json').read_bytes()
    checks=json.loads((folder/'checks.json').read_text())
    rows=[]
    for verdict,check,(case,rep,arm) in zip(report['verdicts'],checks,run.plan(),strict=True):
        f=folder/'runs'/f'{rep}-{case}-{arm}.json'
        row=json.loads(f.read_text())
        assert row['manifest']==digest(manifest)==f.with_suffix('.started').read_text()
        assert digest(row['answer'].encode())==row['sha256']==verdict['sha256']==check['sha256']
        assert check['trace_stats']==inspect_trace(row)
        assert verdict['accepted']==(check['reason']=='pass')
        assert len(row['admitted'])<=16
        assert row['usage']['model']==run.COMMON['model']
        assert row['usage']['tokens']<=96000 and row['usage']['cost']<=.014
        assert set(row['usage']['endpoints_used'])=={'PrimeIntellect'}
        assert row['peak']>1 if arm!='solo' else row['peak']==1
        rows.append(row|verdict)
    assert analysis.summarize(rows)==report['summary']


def test_offline_viewer_and_probes():
    from .build_report import payload, render

    data = payload()
    captured = []
    for study in data['series'].values():
        for r in study['rows']:
            assert bool(r['probe']) == (r['accepted'] and r['domain'] != 'math')
            if r['probe']:
                captured.append(r['probe'])
    assert captured == json.loads((BASE/'stress.json').read_text())
    assert (BASE/'report.html').read_text() == render()
