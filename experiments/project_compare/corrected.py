"""Reproduce the allocation test with safe tool filtering and optional worker reports."""
import argparse
import asyncio
import copy
import json
from pathlib import Path
from unittest.mock import patch

from . import run, diagnostic, analysis
from .projects import BASE, digest

FOLDER=BASE/'corrected'

def menu(schema,names):
    """Intersection only. Restore the entire permitted menu when nothing matches."""
    class Reduced(schema):
        @classmethod
        def model_json_schema(cls,**kwargs):
            original=super().model_json_schema(**kwargs)
            result=copy.deepcopy(original)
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
                    if action=='finish':
                        # Advisory answers may report missing evidence without opening
                        # a new blocking work order. Never synthesize a worker result.
                        props.pop('return_to',None)
                    choices.append(branch)
            if not choices:
                return original
            result['oneOf']=choices
            return result
    return Reduced

def freeze(data):
    v2=diagnostic.freeze(data)
    if v2!=(diagnostic.FOLDER/'manifest.json').read_bytes():
        raise ValueError('Diagnostic manifest mismatch')
    return (json.dumps(dict(base=digest(v2),policy=digest(Path(__file__).read_bytes()),
        script=digest((BASE/'corrected.md').read_bytes()),plan=list(run.plan())),indent=2)+'\n').encode()

async def execute(data,live):
    trial_id=freeze(data)
    if trial_id!=(FOLDER/'manifest.json').read_bytes():
        raise ValueError('Policy changed')
    if live:
        with patch.object(run,'BASE',FOLDER),patch.object(run,'freeze',lambda _:trial_id),\
                patch.object(run,'trial',diagnostic.one),patch.object(run,'settings',diagnostic.settings),\
                patch.object(diagnostic,'menu',menu),patch.object(run,'CONTRACT',run.CONTRACT+
                    ' Advisers only report. Describe uncertainties in the summary, never set return_to.'):
            await run.campaign(data,FOLDER/'runs')
    else:
        with patch.object(analysis,'BASE',FOLDER),patch.object(analysis,'freeze',lambda _:trial_id):
            out=await analysis.audit(data,FOLDER/'runs')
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
