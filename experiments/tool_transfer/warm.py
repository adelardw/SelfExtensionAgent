"""Condition on an existing registry. Shared creation is charged to both paths."""
import argparse
import asyncio
import json
from pathlib import Path
import shutil

from src.security.integrity import inspect
from .run import HERE, manifest, save, trial, CASES
from .report import read, report


async def run(folder):
    assert inspect()['status']=='verified'
    seed = HERE/'typed-index'
    controls = HERE/'optional-index'
    protocol = manifest('low','index',True)
    control_protocol = json.loads((controls/'manifest.json').read_text())
    assert json.loads(json.dumps(protocol))==control_protocol
    assert protocol['config']==json.loads((seed/'manifest.json').read_text())['config']
    for path in (controls,seed):
        read(path)
    folder.mkdir(exist_ok=True,parents=True)
    spec = dict(protocol, physical_runs=3, cap_usd=.015, imported={
        'seed':'typed-index', 'direct':'optional-index','off':'optional-index','session':'optional-index'})
    if not (folder/'manifest.json').exists():
        save(folder/'manifest.json',spec)
    assert json.loads((folder/'manifest.json').read_text())==json.loads(json.dumps(spec))
    for k in CASES:
        for label, src in spec['imported'].items():
            f = HERE/src/f'{k}-{label}.json'
            target = folder/f.name
            if not target.exists():
                shutil.copyfile(f,target)
            assert target.read_bytes()==f.read_bytes()
    slots = asyncio.Semaphore(3)
    await asyncio.gather(*(trial(folder,k,'project',slots,protocol) for k in CASES))
    await report(folder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--live',type=Path,required=True)
    asyncio.run(run(parser.parse_args().live))
