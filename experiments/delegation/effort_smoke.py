"""One opt-in live routing smoke test. Never append to the paired study."""
import argparse
import asyncio
import json
from pathlib import Path
from unittest.mock import patch

from . import study
from src.coding.harness import CodingHarness
from src.security.integrity import inspect, source_hashes


async def run(data, destination):
    assert inspect()['status'] == 'verified'
    key, src, _ = next(x for x in study.inputs() if x[0] == '0-iris')
    cfg = study.settings('solo')
    assert cfg['model'] == 'qwen/qwen3.5-9b' and cfg['max_cost_usd'] == .014
    requests = []
    summary = {}
    original = CodingHarness.run

    async def auto(self, *args, **kwargs):
        kwargs['reasoning'] = 'auto'
        result = await original(self,*args,**kwargs)
        summary.update(policy=result['reasoning_policy'],
                       reasoning_tokens=self.model.usage()['reasoning_tokens'],
                       metered=self.model.usage()['reasoning_usage_calls'])
        return result

    class Capture(study.Ledger):
        async def prepare(self, task):
            await super().prepare(task)
            previous = self.model.on_event
            def record(kind, value):
                if kind == 'request':
                    policy = self.harness.effort_policy.last['main']
                    requests.append({**policy,'wire':value['generation'].get('reasoning')})
                previous(kind,value)
            self.model.on_event = record

    with destination.open('xb') as f:
        with patch('src.coding.orchestration.Orchestrator', Capture), patch.object(CodingHarness, 'run', auto):
            row = await study.trial(src, 'solo', data, asyncio.Semaphore(1), [])
        summary.update(input=key, settings=cfg, requests=requests,
                       runtime={k:v for k,v in source_hashes().items() if k.startswith('src/coding/')},
                       row=row)
        f.write(study.encode(summary))
    print(json.dumps({k:v for k,v in summary.items() if k in ('policy','requests','reasoning_tokens','metered')}))
    print(row['status'],row['accepted'],row['calls'],row['tokens'],row['cost'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('--live',type=Path,required=True,metavar='NEW_FILE')
    options = parser.parse_args()
    asyncio.run(run(options.data, options.live))
