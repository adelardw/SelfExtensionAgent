"""Post-hoc replication on the same tasks. Change allocation for every arm, keep all v1 scores."""
import argparse
import asyncio
import copy
import json
from pathlib import Path
from unittest.mock import patch

from src.coding.budget import BudgetExceeded
from src.coding.supervisor import _active
from . import run
from .analysis import audit
from .projects import BASE, digest

BASE_SETTINGS=run.settings
FOLDER=BASE/'diagnostic'

def settings(arm):
    cfg=BASE_SETTINGS(arm)
    cfg['orchestration']['mind_turns']=2
    return cfg

def menu(schema,names):
    class Reduced(schema):
        @classmethod
        def model_json_schema(cls,**kwargs):
            result=copy.deepcopy(super().model_json_schema(**kwargs))
            choices=[]
            for branch in result.get('oneOf',[]):
                props=branch['properties']
                action=props['action']['const']
                if action=='tool':
                    enum=props['tool']['enum']
                    props['tool']['enum']=[t for t in enum if t in names]
                    if props['tool']['enum']:
                        choices.append(branch)
                elif action in names:
                    choices.append(branch)
            if choices:
                result['oneOf']=choices
            return result
    return Reduced

class Reserved(run.TrialModel):
    """No writing, solutions or generated tool arguments in this adapter."""
    async def _request(self,messages,schema,effort,*,output_cap=None):
        actor=_active.get()
        other=sum(a!='main' for a in self.admissions)
        if actor!='main' and other>=6:
            raise BudgetExceeded('Shared worker allocation exhausted')
        if 'oneOf' in schema.model_json_schema():
            packet=json.loads(messages[-1]['content'])
            generation=self.admissions.count(actor)
            if actor!='main':
                names={'finish'} if generation else {'read','search','share','finish'}
                policy='You are a read-only adviser. Return a specific actionable finding now with finish, or look up one essential fact before your last turn.'
                if generation:
                    policy='Final advisory step. Report the key useful finding with finish now. Omit return_to unless truly blocked.'
            elif packet.get('verified'):
                names={'finish'}
                policy='The public check passed. Finish with the result and verification limits.'
            elif not packet.get('changed'):
                names={'write'} if generation>=2 else {'read','search','context','write','delegate'}
                policy='Create the complete requested artifact with write. Skip commentary and avoid repeated reads.'
            elif not packet.get('failed_checks') or (packet.get('recent') or [{}])[-1].get('tool') in ('write','edit'):
                names={'check'}
                policy='Run the required check on the new version now.'
            else:
                last=packet.get('recent') or [{}]
                names={'edit'} if last[-1].get('tool') in ('read','evidence') else {'edit','read','evidence'}
                policy='Use the last failure and current source to correct the artifact with edit. Preserve all requirements.'
            schema=menu(schema,names)
            messages=copy.deepcopy(messages)
            messages[0]['content']+='\nExecution window. '+policy
        return await super()._request(messages,schema,effort,output_cap=output_cap)

async def one(case,rep,arm,data,slots):
    return await original_trial(case,rep,arm,data,slots,model_cls=Reserved)

original_trial=run.trial
def freeze(data):
    v1=run.freeze(data)
    if v1!=(BASE/'manifest.json').read_bytes():
        raise ValueError('Original manifest mismatch')
    return (json.dumps(dict(base=digest(v1),policy=digest(Path(__file__).read_bytes()),
        script=digest((BASE/'diagnostic.md').read_bytes()),max_non_main=6,mind_turns=2,
        plan=list(run.plan())),indent=2)+'\n').encode()

async def execute(data,live):
    trial_id=freeze(data)
    if trial_id!=(FOLDER/'manifest.json').read_bytes():
        raise ValueError('Policy changed')
    if live:
        with patch.object(run,'BASE',FOLDER),patch.object(run,'freeze',lambda _:trial_id),\
                patch.object(run,'trial',one),patch.object(run,'settings',settings):
            await run.campaign(data,FOLDER/'runs')
    else:
        from . import analysis
        with patch.object(analysis,'BASE',FOLDER),patch.object(analysis,'freeze',lambda _:trial_id):
            out=await audit(data,FOLDER/'runs')
        with (FOLDER/'report.json').open('x') as f:
            json.dump({'summary':out['summary'],'verdicts':[
                {k:r[k] for k in ('case','rep','arm','sha256','accepted','scores','axioms','infra')} for r in out['rows']]},f,indent=2)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('data',type=Path)
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--live',action='store_true')
    g.add_argument('--freeze',action='store_true')
    g.add_argument('--audit',action='store_true')
    args=ap.parse_args()
    if args.freeze:
        FOLDER.mkdir(exist_ok=True)
        with (FOLDER/'manifest.json').open('xb') as f:
            f.write(freeze(args.data))
    else:
        asyncio.run(execute(args.data,args.live))
