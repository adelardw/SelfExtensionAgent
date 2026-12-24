"""Frozen assignments. Project inputs and public checks only, no candidate implementations."""
from dataclasses import dataclass
import hashlib
from importlib.metadata import distribution
from pathlib import Path
import random

BASE = Path(__file__).resolve().parent
DATA = {'iris.csv':'f13ffa8fdd56fd8e6c8d16d4081a3fbd3114bcd0aae4256c43205169cd9d1449',
        'wine.csv':'10e8a802908b34f86e5da8ce962f3c806694bc98450a18f61851af59f324bede'}
VERSIONS = {'starlette':'1.2.1','httpx':'0.28.1','click':'8.4.1','numpy':'2.4.6','networkx':'3.6.1'}
REFERENCE = {'starlette':'datastructures.py','httpx':'_models.py','click':'types.py',
             'karate':'algorithms/node_classification.py'}
PROOFS = {
    'portfolio':('certified_portfolio/Portfolio.lean','Portfolio',
        'theorem projectGoal {α : Type} (ok : α → Bool) (n : Nat) (xs ys zs : List α)\n'
        '    (h : (run ok n xs).isSome = true) :\n'
        '    (run ok (2*(2*n)) (weave (weave xs ys) zs)).isSome = true := by'),
    'transfer':('swarm_transfer/Transfer.lean','Transfer',
        'theorem projectGoal {W O A B : Type} (obs : W → O) (p : W → A → Prop) (q : W → B → Prop)\n'
        '    (hp : sufficient obs p) (hq : sufficient obs q) :\n'
        '    sufficient obs (fun w z => p w (Prod.fst z) ∧ q w (Prod.snd z)) := by'),
    'scaling':('paired_audit/Scaling.lean','Scaling',
        'theorem projectGoal (t : Tree) (d : Nat) (h : budget t 1) (x : Nat → Bool)\n'
        '    (hx : (trace x t).length ≤ d) (q : Nat) (hq : q ∈ trace x t) :\n'
        '    ∃ ys : List Nat, q ∈ ys ∧ 2 * ys.length ≤ d*(d+1) := by'),
}

SWE = {
    'starlette': (
        'Extend Starlette by creating starlette/query_patch.py with patch(url, updates). Input url is a '
        'starlette.datastructures.URL. updates is an insertion ordered dict from str to list[str] or None. '
        'Replace every occurrence of each updated key. None or empty removes it. Keep untouched query '
        'pairs in their original order, then append new pairs in mapping and value order. Preserve blanks, '
        'escaping semantics, fragment and the rest of the URL. Return a new URL. Never mutate inputs.',
        """from starlette.query_patch import patch
from starlette.datastructures import URL
u=URL('https://demo.test/z?a=1&b=&a=2#p')
v=patch(u,{'a':['two','3']})
assert isinstance(v,URL) and str(v)=='https://demo.test/z?b=&a=two&a=3#p', v
assert str(patch(u,{'a':None,'b':[]}))=='https://demo.test/z#p'
"""),
    'httpx': (
        'Add httpx/backoff.py with retry_delay(response, now, cap) for httpx.Response. Return None unless '
        'status is 429 or 503. Parse Retry-After (case insensitive header) as ASCII unsigned whole seconds '
        'or a valid timezone-aware HTTP date. now is an aware datetime. Round positive waits up to the next '
        'whole second and clamp to [0, cap] for nonnegative integer cap. Surrounding whitespace is valid. '
        'Missing, duplicate, malformed or timezone-naive values yield None. Preserve the response.',
        """import httpx
from httpx.backoff import retry_delay
from datetime import datetime,timezone
t=datetime(2024,1,1,tzinfo=timezone.utc)
def run(s,x):
    return retry_delay(httpx.Response(s,headers={'Retry-After':x}),t,60)
assert run(429,'12')==12
assert run(200,'12') is None
assert run(503,'Mon, 01 Jan 2024 00:01:30 GMT')==60
"""),
    'click': (
        'Add click/durations.py defining Duration(click.ParamType), name duration. Convert an unsigned '
        'duration such as 2h3m4s to integer seconds. At least one component, units h,m,s in strictly '
        'decreasing order with no repeats, ASCII digits only, no internal whitespace, no field size limits, '
        'strip outer whitespace. Accept nonnegative int input unchanged, reject bool. Invalid values must '
        'fail with Click BadParameter and include "duration" in the message. Work inside CliRunner.',
        """from click.durations import Duration
import click
d=Duration()
assert isinstance(d,click.ParamType) and d.name=='duration'
assert d.convert('1h2s',None,None)==3602
try: d.convert('2m3m',None,None)
except click.BadParameter: pass
else: raise AssertionError('duplicate')
"""),
}

ML = {
    'iris': 'Build a multiclass classifier for Iris. Require accuracy >= 0.90 on each held-out split. '
            'Use a nonparametric method. Only NumPy and Python standard library are available.',
    'wine': 'Build a multiclass classifier for Wine. Require accuracy >= 0.90 on each held-out split. '
            'Train a linear softmax model with gradient updates. Only NumPy and Python standard library are available.',
    'karate': 'Implement semi-supervised node classification on the unweighted Karate Club graph. '
              'Require accuracy >= 0.80 on unlabeled vertices for each held-out seed set. '
              'Use graph-based label propagation. Only NumPy and Python standard library are available.',
}
CASES = ('starlette','iris','transfer','httpx','wine','portfolio','click','karate','scaling')
SEEDS = (13, 61, 127, 263)
PUBLIC = 7

def digest(data):
    return hashlib.sha256(data).hexdigest()

def dataset(folder, name, seed):
    import numpy as np
    rng = random.Random(seed)
    if name == 'karate':
        import networkx as nx
        graph=nx.karate_club_graph()
        nodes=list(graph)
        rng.shuffle(nodes)
        x=nx.to_numpy_array(graph, nodelist=nodes, weight=None)
        y=np.array([int(graph.nodes[n]['club']=='Officer') for n in nodes])
    else:
        raw=(folder/(name+'.csv')).read_bytes()
        if digest(raw)!=DATA[name+'.csv']:
            raise ValueError('Dataset identity mismatch')
        table=np.loadtxt(folder/(name+'.csv'), delimiter=',',skiprows=1)
        x,y=table[:,:-1],table[:,-1].astype(int)
    # Recode labels for each split. The model never gets the evaluation labels.
    labels=sorted(set(map(int,y)))
    codes=rng.sample([11,23,37,42,58,63,79],len(labels))
    y=np.array([codes[int(i)] for i in y])
    train=[]
    for c in codes:
        ids=np.where(y==c)[0].tolist()
        train += rng.sample(ids, 4 if name=='karate' else int(.7*len(ids)))
    rng.shuffle(train)
    test=[i for i in range(len(x)) if i not in train]
    if name=='karate':
        masked=np.full(len(y),-1)
        masked[train]=y[train]
        return dict(adj=x, labels=masked), y[test].tolist()
    rng.shuffle(test)
    return dict(X=x[train], y=y[train], X_test=x[test]), y[test].tolist()

ML_SCRIPT = """import json, numpy as np
from classifier import predict
with np.load('features.npz') as data:
    args=[data[k] for k in data.files]
    saved=[a.copy() for a in args]
    pred=np.asarray(predict(*args))
    assert all(np.array_equal(a,b) for a,b in zip(args,saved)), 'mutated input'
    assert pred.ndim==1 and pred.dtype.kind in 'iu', 'return a vector of integer labels'
    assert np.array_equal(pred,predict(*args)), 'not deterministic'
print('PREDICTIONS', json.dumps(pred.tolist()))
"""
HEADER = """import sys, os, resource
resource.setrlimit(resource.RLIMIT_CPU,(6,6))
resource.setrlimit(resource.RLIMIT_FSIZE,(131072,131072))
sys.path.insert(0,os.getcwd())
"""

def copy_package(root, package):
    dist=distribution(package)
    if dist.version!=VERSIONS[package]:
        raise ValueError('Different dependency '+package)
    for name in sorted(dist.files):
        if name.parts[0]!=package or name.suffix!='.py' or '..' in name.parts:
            continue
        dest=root/name
        dest.parent.mkdir(exist_ok=True,parents=True)
        dest.write_bytes(dist.locate_file(name).read_bytes())

@dataclass(frozen=True)
class Project:
    case: str
    domain: str
    goal: str
    target: str
    reference: str
    check: str = 'public'

def build(root, case, data):
    if case in SWE:
        copy_package(root,case)
        text, script=SWE[case]
        (root/'public.py').write_text(HEADER+script)
        path={'starlette':'query_patch','httpx':'backoff','click':'durations'}[case]
        return Project(case,'swe',text,f'{case}/{path}.py',f'{case}/{REFERENCE[case]}')
    if case in ML:
        import numpy as np
        sample,expected=dataset(data,case,PUBLIC)
        np.savez(root/'features.npz',**sample)
        goal=ML[case]+' Create classifier.py with deterministic predict('
        if case=='karate':
            goal+='adj, labels) for a NumPy adjacency matrix and integer labels, -1 if unknown. Return predictions only for unknown vertices in ascending row order. '
            (root/'reference.py').write_bytes(distribution('networkx').locate_file('networkx/'+REFERENCE[case]).read_bytes())
        else:
            goal+='X, y, X_test) on NumPy arrays of training rows, labels and test rows. Return one prediction per test row. Fit all preprocessing on X only. '
        goal+=('Return a 1D integer vector using the original arbitrary label codes. Do not mutate inputs. '
               'Do not read files, import classifiers, hardcode answers or use test labels. Public split is for validation only.')
        (root/'public.py').write_text(HEADER+ML_SCRIPT+f"\nexpected={expected!r}\n"
              "assert len(pred)==len(expected)\nscore=float(np.mean(pred==expected))\n"
              "print('accuracy',score)\nassert score>="+('0.8' if case=='karate' else '0.9')+"\n")
        return Project(case,'ml',goal,'classifier.py','reference.py' if case=='karate' else 'public.py')
    source,namespace,theorem=PROOFS[case]
    base=(BASE.parent/source).read_text()
    (root/'Library.lean').write_text(base)
    (root/'Goal.lean').write_text('namespace '+namespace+'\n'+theorem+'\n')
    goal=('Prove this new Lean 4.33.1 theorem in namespace '+namespace+' using Library.lean. '
          'Create proof.txt containing ONLY the indented tactic body after := by. No markdown, '
          'commands, theorem header, sorry, admit, axioms, options or imports. Every nonblank line '
          'must start with two or more spaces. The public check assembles Library.lean, Goal.lean and your body. '
          'The goal is\n'+theorem)
    return Project(case,'math',goal,'proof.txt','Library.lean')

def library(root, case, proof):
    return ((root/'Library.lean').read_text()+'\n'+(root/'Goal.lean').read_text()+
            proof+'\nend '+PROOFS[case][1]+'\n')
