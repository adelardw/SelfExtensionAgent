"""Only read the frozen artefacts. Offline grading is a separate sandboxed command."""
import csv

from .analyze import records, report
from .study import BASE, PREVIOUS, digest, inputs, read


def test_repair_ledger_is_consistent():
    blocks = list(records())
    assert len(blocks) == 11
    frozen = read(BASE/'manifest.json')
    assert frozen['plan'] == [[k, r['sha256'], order] for k,r,order in inputs()]
    for name,value in frozen['driver'].items():
        root = PREVIOUS if name == 'corrected.py' else BASE
        assert digest((root/name).read_bytes()) == value
    summary = report(blocks)
    assert summary == read(BASE/'report.json')
    assert summary['clean_triples'] == 10
    assert summary['bounds_including_log_only'] == {'solo':[2,4], 'masked':[1,1], 'advice':[0,1]}
    assert all(v['same_inputs'] and v['same_summary'] and v['hidden'] and v['delivered']
               for v in summary['audit'].values())
    with (BASE/'results.csv').open() as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 33
    for row,(key,r) in zip(rows, ((k,r) for k,v in blocks for r in v.values()), strict=True):
        assert (row['trial'],row['arm'],row['sha256']) == (key, r['arm'],r['sha256'])
        assert int(row['accepted']) == r['accepted'] and int(row['tokens']) == r['tokens']
        assert float(row['cost']) == r['cost']
        assert int(row['calls']) == r['calls'] and int(row['delivered']) == r['delivered']


def test_replay_is_charged_once_for_each_matched_pair():
    for _,v in records():
        a,b = v['advice'],v['masked']
        assert all(r['budget']['main_floor']==10 and r['budget']['call_limit']==16 for r in v.values())
        assert not v['solo']['replay']['calls'] and not v['solo']['budget']['auxiliary_calls']
        assert sorted([a['replay']['calls'],b['replay']['calls']]) == [0,2]
        assert a['budget']['auxiliary_calls'] == b['budget']['auxiliary_calls'] == 2
        assert a['adviser_inputs'] == b['adviser_inputs'] and a['advice'] == b['advice']


def test_runtime_agrees_with_lean_exact_gate():
    from itertools import product
    from src.coding.budget import TokenBudget
    for cap in range(1,33):
        for keep in range(1,cap+1):
            b = TokenBudget(1000)
            b.protect(object(), calls=cap, main=keep, tokens=0, usd=0)
            for p,a in product(range(cap+1),repeat=2):
                b.main_calls, b.aux_calls = p,a
                assert (b.auxiliary_left > 0) == (keep+a+1 <= cap and p+a+1+min(3,keep) <= cap)


def test_effort_smokes_preserve_failures_and_wire_control():
    cases = [read(BASE/f'effort_{name}.json') for name in ('smoke','adjusted','final')]
    reference = next(src['sha256'] for key,src,_ in inputs() if key == '0-iris')
    from .study import check
    for case in cases:
        row = case['row']
        check(row)
        assert row['source'] == reference and row['arm'] == 'solo'
        assert case['settings'] == cases[0]['settings']
        assert len(case['requests']) == row['budget']['main_calls'] == case['metered']
        assert sum(case['policy']['turns'].values()) == len(case['requests'])
        assert all(r['wire'] == {'enabled':r['level']!='low'} for r in case['requests'])
    final = cases[-1]
    assert final['policy']['truncated_actors'] == ['main']
    assert any(r['reason']=='truncated_output' for r in final['requests'])
    assert {r['level'] for r in final['requests']} == {'low','medium','high'}
    assert final['row']['stop']=='failed_check_limit'
