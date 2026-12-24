"""Run from the repo root. Default action is offline verification."""
import argparse
import asyncio
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.project_compare import run, corrected
from experiments.project_compare.evaluate import grade
from experiments.project_compare.projects import BASE as PREVIOUS, build, digest
from src.coding.budget import budget_for
from src.coding.harness import CodingHarness
from src.coding.orchestration import Orchestrator
from src.coding.supervisor import _active
from src.runtime import hitl, run_context

BASE = Path(__file__).resolve().parent
ARMS = ('solo', 'advice', 'masked')


def read(path):
    return json.loads(path.read_text())


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)+'\n').encode()


def inputs():
    rng = random.Random(1729)
    for v in read(PREVIOUS/'corrected/report.json')['verdicts']:
        if v['arm'] != 'solo':
            continue
        key = f"{v['rep']}-{v['case']}"
        r = read(PREVIOUS/'corrected/runs'/(key+'-solo.json'))
        assert r['sha256'] == v['sha256'] == digest(r['answer'].encode())
        if r['answer'] and not r['public_pass']:
            yield key, r, rng.sample(ARMS,3)


def settings(arm):
    cfg = run.settings('adaptive')
    cfg.update(max_delegates=int(arm != 'solo'), source_prefetch_bytes=4900)
    cfg['orchestration'].update(observer=False, decision={'max_calls':0}, max_nodes=2,
        allocation=dict(enabled=True, max_model_calls=16, integration_calls=10, consult_after=1))
    return cfg


def manifest(data):
    runtime = run.manifest(data)
    runtime['settings'] = {a:settings(a) for a in ARMS}
    runtime['plan'] = [(k,r['sha256'],a) for k,r,a in inputs()]
    runtime['driver'] = {p.name:digest(p.read_bytes()) for p in
                         [BASE/'study.py', BASE/'protocol.md', PREVIOUS/'corrected.py']}
    return encode(runtime)


class Ledger(Orchestrator):
    def subtask_ledger(self, parent='main'):
        value = super().subtask_ledger(parent)
        if self.model.arm == 'masked' and parent == 'main':
            for item in value['items']:
                item['summary'] = ''
        return value

    async def prepare(self, task):
        await super().prepare(task)
        self.scheduler.nodes['main'].ceiling &= run.COMMON_TOOLS
        original = self.model.on_event
        def event(kind, value):
            if kind == 'request' and _active.get() == 'main':
                serialized = '\n'.join(str(m['content']) for m in value['messages'])
                q = self.model.advice
                if q and (q in serialized or json.dumps(q, ensure_ascii=False)[1:-1] in serialized):
                    self.model.visible += 1
                for m in value['messages']:
                    try:
                        packet = json.loads(m['content'])
                    except (ValueError,TypeError):
                        continue
                    if isinstance(packet,dict) and any(x.get('summary') == q and q
                            for x in packet.get('subtasks',{}).get('items',[])):
                        self.model.delivered += 1
            original(kind,value)
        self.model.on_event = event


class Trial(run.TrialModel):
    def __init__(self, cfg, slots, arm, tape):
        super().__init__(cfg, slots)
        self.arm = arm
        self.tape = tape
        self.replay = bool(tape) and arm != 'solo'
        self.reused = self.delivered = self.visible = 0
        self.virtual = dict(cost=0., tokens=0, calls=0)
        self.advice = ''
        self.worker_inputs = []

    async def __call__(self, messages, schema, effort):
        if _active.get() == 'main':
            packet = json.loads(messages[-1]['content'])
            last = (packet.get('recent') or [{}])[-1].get('tool')
            if not self.admissions or last == 'edit':
                names = {'check'}
            elif packet.get('verified'):
                names = {'finish'}
            elif last == 'read':
                names = {'edit'}
            else:
                names = {'edit', 'read'}
            return await super().__call__(messages, corrected.menu(schema,names), effort)
        # Reuse the identical structured actions of the real adviser. Never synthesize one.
        self.worker_inputs.append(digest(encode([messages, schema.model_json_schema(), effort])))
        if self.replay and self.reused < len(self.tape):
            record = self.tape[self.reused]
            u = record['usage']
            with budget_for(self).reserve(u['tokens']) as r:
                r.sent = True
            self.cost += u['cost']
            for k in self.virtual:
                self.virtual[k] += u[k]
            self.admissions.append(_active.get())
            self.reused += 1
            action = schema.model_validate(record['action'])
        else:
            if self.replay:
                from src.coding.budget import BudgetExceeded
                raise BudgetExceeded('Shared adviser did not finish')
            before = self.usage()
            action = await super().__call__(messages, schema, effort)
            after = self.usage()
            self.tape.append(dict(action=action.model_dump(), usage={
                k:after[k]-before[k] for k in self.virtual}))
        if action.action == 'finish':
            self.advice = action.summary[:400]
        return action


async def trial(source, arm, data, slots, tape):
    case = source['case']
    with TemporaryDirectory() as td:
        root = Path(td)
        p = build(root, case, data)
        (root/p.target).write_text(source['answer'])
        cfg = settings(arm)
        model = Trial(cfg, slots, arm, tape)
        def factory(*args):
            ws = run.ProjectLab(*args)
            ws.project, ws.data = p, data
            return ws
        engine = CodingHarness(root, model=model, config=cfg, workspace_factory=factory,
                               system_prompt='Repair the existing file with edit. Run check public after changes. '
                               'Only main may edit. Finish when verified.')
        task = (p.goal + f' An earlier attempt exists in {p.target}. Repair only {p.target}. '
                f'Reference: {p.reference}. Run public first to reproduce, edit, then run public again. '
                'An optional adviser report is an unverified suggestion.')
        with run_context.request_scope(f"{case}-{source['rep']}-{arm}",'trial'):
            hitl.set_work_mode('auto')
            result = await engine.run(task, reasoning='low', session_id='repair')
        answer = (root/p.target).read_text()
        verdict = await grade(case, answer, data)
        events = [json.loads(x) for x in (engine.workspace.directory/'supervisor.jsonl').read_text().splitlines()]
        u = model.usage()
        row = dict(arm=arm, status=result['status'], stop=result['completion']['state'],
            source=source['sha256'], answer=answer, sha256=digest(answer.encode()),
            accepted=verdict['ok'], scores=verdict.get('scores'), axioms=verdict.get('axioms'),
            public='public' in engine.workspace.passed, case=case, rep=source['rep'], domain=p.domain,
            calls=u['calls']+model.virtual['calls'], tokens=u['tokens']+model.virtual['tokens'],
            cost=round(u['cost'],8), replay=model.virtual, problems=model.problems, estimated=u['cost_estimated'],
            failed_requests=u['failed_requests'], endpoints=u['endpoints_used'], budget=result['token_budget'],
            admissions=model.admissions, adviser_inputs=model.worker_inputs, advice=model.advice,
            delivered=model.delivered, matched_text=model.visible,
            trace=[[e['agent'],e['text'],e['ok']] for e in events if e['kind']=='action'],
            choices=[{k:v for k,v in e.items() if k not in ('ts','agent')} for e in events
                     if e['kind'] in ('team-choice','consultation')])
        check(row)
        return row


def check(r):
    assert digest(r['answer'].encode()) == r['sha256']
    assert 0 < r['calls'] <= len(r['admissions']) <= 16 and r['cost'] <= .014
    assert set(r['endpoints']) == {'PrimeIntellect'} and r['tokens'] <= r['budget']['accounted'] <= 96000
    assert not r['budget']['reserved'] and r['budget']['auxiliary_calls'] <= 6
    assert r['budget']['main_calls'] + r['budget']['auxiliary_calls'] <= 16
    assert r['arm'] == 'advice' or not r['delivered']
    assert r['arm'] != 'solo' or not r['adviser_inputs']
    assert str(Path.home()) not in str(r) and 'sk-or-' not in str(r)


async def execute(data, live):
    version = manifest(data)
    assert (BASE/'manifest.json').read_bytes() == version
    slots = asyncio.Semaphore(3)
    parallel = asyncio.Semaphore(3)
    async def block(key, source, arms):
        async with parallel:
            path = BASE/'runs'/f'{key}.json'
            if live and not path.exists():
                with path.with_suffix('.started').open('x') as marker:
                    marker.write(digest(version))
                tape = []
                rows = []
                for arm in arms:
                    r = await trial(source, arm, data, slots, tape)
                    rows.append(r)
                    print(key,arm,r['accepted'],r['calls'],len(r['adviser_inputs']),r['delivered'],flush=True)
                with path.open('xb') as f:
                    f.write(encode(rows))
            else:
                assert path.with_suffix('.started').read_text() == digest(version)
                for a,r in zip(arms, read(path), strict=True):
                    check(r)
                    assert (r['arm'],r['case'],r['rep'],r['source']) == (a,source['case'],source['rep'],source['sha256'])
                    v = await grade(r['case'],r['answer'],data)
                    assert (v['ok'],v.get('scores'),v.get('axioms')) == (r['accepted'],r['scores'],r['axioms'])
                print(key,'verified',flush=True)
    (BASE/'runs').mkdir(exist_ok=True)
    with patch('src.coding.orchestration.Orchestrator', Ledger):
        await asyncio.gather(*(block(*row) for row in inputs()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument('--live',action='store_true')
    opt.add_argument('--freeze',action='store_true')
    args = parser.parse_args()
    if args.freeze:
        with (BASE/'manifest.json').open('xb') as f:
            f.write(manifest(args.data))
    else:
        asyncio.run(execute(args.data,args.live))
