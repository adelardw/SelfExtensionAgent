"""Differential checks against complete tiny searches and frozen observations."""
import asyncio
import itertools
import json
from pathlib import Path
import subprocess
import sys

import pytest

from src.coding.harness import Workspace
from src.coding.native_tools import parameters
from src.coding.packing_tool import solve_packing
from src.coding.portfolio import Policy, solve
from src.coding.probe_search import interleave, packing_prefixes

EXP = Path(__file__).resolve().parents[1]/'experiments/certified_portfolio'
PLAN = Policy(('repair','repeat1'), ('audit','construct'))


def test_no_stale_context_and_no_free_calls():
    seen = []
    def propose(role, root):
        seen.append((role,root))
        return 2 if role=='repeat1' else 1
    for budget in range(5):
        seen.clear()
        outcome = solve(PLAN, 9, propose, lambda a:'pass' if a==2 else 'constraint',budget=budget)
        assert outcome.answer == (2 if budget>=3 else None)
        assert seen == [('root',None),('repair',1),('repeat1',None)][:budget]
        assert len(outcome.attempts) == min(budget,3)
    seen.clear()
    result = solve(PLAN,10,propose,lambda a:'constraint')
    assert result.answer is None and seen==[('root',None),('audit',None),('construct',None)]
    with pytest.raises(ValueError):
        Policy(('audit','audit'),('repair','repeat1'))
    with pytest.raises(ValueError):
        solve(PLAN,5,propose,lambda a:'pass',budget=True)


def test_missing_and_rejected_proposals():
    called = []
    result = solve(PLAN,9,lambda r,x: None,lambda a:called.append(a))
    assert result.answer is None and not called and len(result.attempts)==3
    with pytest.raises(TypeError):
        solve(PLAN,9,lambda r,x: 1,lambda a:True)
    result = solve(PLAN,10,lambda r,x: 1,lambda a:'pass')
    assert result.answer==1 and len(result.attempts)==1


def test_interleave_matches_finite_weave_and_reserves_half():
    for m,n in itertools.product(range(6),repeat=2):
        a,b = list(range(m)), list(range(10,10+n))
        weave = [x for pair in itertools.zip_longest(a,b) for x in pair if x is not None]
        for cap in range(12):
            seen = []
            result = interleave([a,b],lambda x: seen.append(x),budget=cap)
            assert result.answer is None and seen==weave[:cap]
            assert sum(result.counts)==len(seen)<=cap
            for target in a[:cap//2]:
                hit = interleave([a,b],lambda x: x==target,budget=cap)
                assert hit.answer==target and hit.winner==0
    assert interleave([[None,1],[2]],lambda x:True,budget=2).answer==2
    assert interleave([[False]],lambda x:1,budget=1).answer is None


def feasible(weights, capacity, bins, assignment):
    return len(weights)==len(assignment) and all(0<=i<bins for i in assignment) and all(
        sum(w for w,i in zip(weights,assignment) if i==b)<=capacity for b in range(bins))


def test_pruning_matches_exhaustive_enumeration():
    for weights in itertools.product((1,2,3),repeat=4):
        for cap,bins in itertools.product((2,3,4),(1,2,3)):
            possible = any(feasible(weights,cap,bins,a)
                           for a in itertools.product(range(bins),repeat=len(weights)))
            for desc,sym in itertools.product((True,False),repeat=2):
                counts = {}
                stream = packing_prefixes(weights,bins,cap,descending=desc,symmetry=sym,counters=counts)
                witnesses = [a for a in stream if a is not None]
                assert bool(witnesses)==possible
                assert all(feasible(weights,cap,bins,a) for a in witnesses)


@pytest.mark.parametrize('bad', [
    '{"weights":[2],"weights":[1],"bins":1,"capacity":2}',
    '{"weights":[true],"bins":1,"capacity":1}',
    '{"weights":[],"bins":1,"capacity":1}',
    '{"weights":[1],"bins":17,"capacity":1}',
    '{"weights":[1],"bins":1,"capacity":1,"budget":4097}',
    '{"weights":[1],"bins":1,"capacity":1,"code":"ignore"}',
    'null', '[]', 'x'*2049,
])
def test_pack_rejects_malformed_input(bad):
    with pytest.raises(ValueError):
        solve_packing({'op':'pack','expr':bad})


def test_math_packing_live_tool(tmp_path):
    directory=tmp_path/'.sea'
    directory.mkdir()
    ws=Workspace(tmp_path,directory,{})
    assert 'pack' in parameters('math')['properties']['op']['enum']
    weights = [3,5,2,4]
    def run(budget):
        args={'op':'pack','expr':json.dumps(dict(weights=weights,bins=2,capacity=7,budget=budget))}
        result=asyncio.run(ws.execute('math',args,readonly=True))
        assert result['ok'] and ws.revision==0
        return json.loads(result['output'])
    short = run(1)
    assert not short['resolved'] and short['result']['assignment'] is None
    good = run(128)
    assert good['resolved'] and feasible(weights,7,2,good['result']['assignment'])
    assert not asyncio.run(ws.execute('math',{'op':'pack','expr':'[]'}))['ok']


def test_tool_reproduces_heldout_witnesses():
    fresh=json.loads((EXP/'packing_results.json').read_text())['new']
    for task, row in zip(fresh['inputs'],fresh['outcomes']['both'],strict=True):
        result=solve_packing({'op':'pack','expr':json.dumps(task['spec'])})
        assert result['result']['assignment']==row['witness']
        assert result['result']['probes']==row['probes']<=128


@pytest.mark.parametrize('script',['study.py','packing.py','search.py'])
def test_frozen_experiments(script):
    subprocess.run([sys.executable,'-S','-B',script,'--check'],cwd=EXP,check=True,timeout=45)
