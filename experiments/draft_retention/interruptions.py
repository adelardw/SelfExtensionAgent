"""Paired fault injection on finite values. Scripted actors and critics, real isolated probes.

Run in an offline checkout with the harness dependencies. No model or credential required.
"""
import argparse
import asyncio
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.draft_retention import replay
from src.coding.harness import CodingHarness
from src.runtime import hitl


def program(problem):
    """Fixed test programs selected by family. No candidate values or labels as input."""
    family, data = problem['family'], problem['inputs']
    prefix = 'data=' + repr(data) + '\n'
    if family == 'conditional_urn':
        return prefix + '''from math import comb
r,b,d = data
w = [(x,comb(r,x)*comb(b,d-x)) for x in range(d)]
ans = Fraction(sum(x*p for x,p in w),sum(p for x,p in w))''', {'value':'ans'}
    if family == 'markov_hitting':
        return prefix + '''m=[[Fraction(int(i==j))-Fraction(x) for j,x in enumerate(row[:-1])]+[Fraction(1)] for i,row in enumerate(data[:-1])]
for i in range(len(m)):
    m[i]=[x/m[i][i] for x in m[i]]
    for j in range(len(m)):
        if j!=i:
            m[j]=[x-m[j][i]*y for x,y in zip(m[j],m[i])]''', {'value':'m[0][-1]'}
    if family == 'network_reliability':
        return prefix + '''edges=data['edges']
ans=Fraction()
for mask in range(1<<len(edges)):
    p=Fraction(1)
    groups=list(range(5))
    for j,(a,b,q) in enumerate(edges):
        if (mask>>j)&1:
            p*=Fraction(q)
            groups=[groups[a] if v==groups[b] else v for v in groups]
        else:
            p*=1-Fraction(q)
    if groups[0]==groups[4]:
        ans+=p''', {'probability':'ans'}
    if family == 'negative_dag':
        return prefix + '''states=[(0,[0])]
paths=[]
while states:
    c,seq=states.pop()
    if seq[-1]==5:
        paths.append((c,seq))
    states.extend((c+w,seq+[b]) for a,b,w in data['edges'] if a==seq[-1])
best=min(c for c,seq in paths)
valid=[seq for c,seq in paths if c==best]
def witness(path):
    return path in valid''', {'count':'len(valid)', 'distance':'best', 'path':'witness'}
    if family == 'constrained_assignment':
        return prefix + '''from itertools import permutations
cost=data['matrix']
options=[]
for choice in permutations(range(6),4):
    weights=[cost[i][j] for i,j in enumerate(choice)]
    if None not in weights:
        options.append((sum(weights),list(choice)))
best=min(x for x,_ in options)
valid=[v for x,v in options if x==best]
def witness(choice):
    return choice in valid''', {'count':'len(valid)', 'assignment':'witness', 'cost':'best'}
    if family == 'bipartite_cover':
        return prefix + '''from itertools import combinations
def covers(group):
    return all(a in group or b in group for a,b in data['edges'])
best=next(n for n in range(10) if any(covers(g) for g in combinations(data['nodes'],n)))
def witness(group):
    return len(set(group))==len(group)==best and set(group)<=set(data['nodes']) and covers(group)''', {
            'size':'best', 'vertices':'witness'}
    raise ValueError('unknown family')


class Script:
    """Control the actor and reviewer to isolate dispatch, binding and acceptance."""
    def __init__(self, problem, answer):
        self.code, self.outputs = program(problem)
        self.answer = answer
        self.calls = Counter()

    async def __call__(self, messages, schema, effort):
        kind = schema.__name__
        self.calls[kind] += 1
        if kind == 'TaskContract':
            return schema.model_validate(dict(requirements=[
                dict(id='r1', text='Compute the requested finite values', validation='model_evidence')],
                domains=['mathematics'], response_format='json', response_keys=sorted(self.outputs)))
        if kind == 'AnswerProgram':
            packet = json.loads(messages[-1]['content'])
            if 'candidate_answer' in packet or sorted(self.outputs) != packet['answer_fields']:
                raise ValueError('probe input drift')
            return schema.model_validate(dict(code=self.code,outputs=self.outputs,limitation='Finite values only'))
        if kind == 'ReviewSchema':
            eid = json.loads(messages[-1]['content'])['active_verification'][0]['id']
            return schema.model_validate(dict(aligned=True, ready=True, issues=[], next_mode='verify',
                                              criteria={'r1':{'status':'supported','evidence':[eid]}}))
        if kind != 'ScopedTurn':
            raise ValueError('Unexpected role')
        return schema.model_validate(dict(action='finish', summary=self.answer))


async def paired(problem, answer, expected):
    config = {'planning':'adaptive', 'learn':False, 'allow_web':False, 'checks':{}, 'max_turns':1,
              'trajectory_logging':False, 'orchestration':{
                  'enabled':True, 'auto_domains':True, 'same_model':True, 'observer':False,
                  'critic':{'enabled':True, 'active':True, 'max_calls':2,
                            'answer_verification':True, 'resolve_answer_conflicts':False}}}
    task = ('Compute the finite fields for ' + json.dumps(problem, sort_keys=True) +
            '. Return JSON with ' + ', '.join(sorted(answer)) + '.')
    outcomes = {}
    for arm in ('regenerate', 'retry'):
        with tempfile.TemporaryDirectory(prefix='paired-') as tmp:
            root = Path(tmp)
            model = Script(problem, answer)
            first = await CodingHarness(root, model=model, config=config).run(task)
            if (first['status'] != 'paused' or not first['completion']['verification_pending']
                    or model.calls != {'TaskContract':1, 'ScopedTurn':1}):
                raise ValueError('First-stage fault injection did not trigger')
            if arm == 'regenerate':
                # Ablate only the ticket in our disposable fixture. Keep all draft references.
                path = Path(first['checkpoint'])
                state = json.loads(path.read_text())
                del state['pending_review']
                path.write_text(json.dumps(state))
            model = Script(problem, answer)
            resumed = await CodingHarness(root, model=model, config=config).run('', resume=True)
            records = [json.loads(p.read_text()) for p in Path(resumed['checkpoint']).parent.glob('[0-9]*.json')]
            bound = [v for v in records if v.get('tool') == 'answer' and v.get('answer_binding')]
            if len(bound) != 1 or bound[0]['ok'] != expected:
                raise RuntimeError('Missing or incorrect executable check. Inspect host isolation.')
            if (resumed['completion']['verification_retried'] != (arm=='retry')
                    or resumed['status'] != ('done' if expected else 'paused')):
                raise RuntimeError('Unexpected delivery')
            outcomes[arm] = model.calls + Counter({resumed['status']: 1})
    return outcomes


async def run():
    data = (replay.ROOT/'events.json').read_bytes()
    if hashlib.sha256(data).hexdigest() != replay.DIGEST:
        raise ValueError('Input mismatch')
    data = json.loads(data)
    replay.verify(data)
    unique = {}
    for r in data['runs']:
        for e in r['events']:
            if e['form']=='match' and e['text_present']:
                key = r['problem'], json.dumps(e['answer'], sort_keys=True)
                unique[key] = e['hit']
    totals = {'regenerate':Counter(), 'retry':Counter()}
    observations = []
    for (i, answer), expected in unique.items():
        result = await paired(data['problems'][i], json.loads(answer), expected)
        observations.append(dict(problem=i, answer=json.loads(answer), arms=result))
        for arm, calls in result.items():
            totals[arm].update(calls)
    return dict(pairs=len(unique), instances=len({i for i,_ in unique}), resume=totals,
                observations=observations,
                protocol='scripted finite outputs, induced review budget stop, real isolated checks')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    hitl.set_work_mode('auto')
    result = asyncio.run(run())
    if args.check and json.loads((replay.ROOT/'paired.json').read_text()) != result:
        raise SystemExit('Mismatch in paired result')
    print(json.dumps(result, sort_keys=True, indent=2))
