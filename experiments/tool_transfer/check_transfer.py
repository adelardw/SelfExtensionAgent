"""Independent replay of model-created functions. No provider, no first-task patch."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.coding.harness import Workspace
from src.coding.project_tools import ProjectTools, digest
from src.runtime import hitl, run_context
from .index_tasks import FILES, classes
from .report import read
from .run import HERE, indexing


async def replay(folder):
    results = read(folder)
    records = {}
    for case, files in FILES.items():
        seed = results[case,'seed']
        follow = results[case,'project']
        creation, = [event for event in seed['actions'] if event['action']=='make_tool' and event['ok']]
        spec, = map(json.loads,seed['exported'])
        key = digest(spec)
        assert spec['code'] == 'function solve(data){\n'+creation['args']['js_body'].strip()+'\n}'
        assert json.loads(spec['tests']) == [[t['input'],t['expected']] for t in creation['args']['examples']]
        assert creation['receipt']['sha256']==key
        used, = [event for event in follow['actions'] if event['action']=='use_tool' and event['ok']]
        assert used['receipt']['reused'] and used['receipt']['sha256']==key
        with TemporaryDirectory() as tmp, run_context.request_scope('audit-'+case,'trial'):
            hitl.set_work_mode('auto')
            root = Path(tmp).resolve()
            indexing(root,case,2)
            registry = ProjectTools(root,'project')
            (root/'.sea/project-tools'/registry.owner/(key+'.json')).write_text(seed['exported'][0])
            ws = Workspace(root,root/'.sea/validation',{})
            ws.project_tools = ProjectTools(root,'project')
            try:
                obs = await ws.execute('use_tool',used['args'])
                assert obs['ok'] and obs['output']==used['output']
                cases = []
                for file in files[2:]:
                    names = classes(root/case/file)
                    probe = list(reversed(names))+names[:2]+['_Private']
                    result = await ws.execute('use_tool',dict(name=spec['name'],data=probe))
                    expected = sorted({s for s in probe if not s.startswith('_')})
                    ok = result['ok'] and json.loads(result['output'])==expected
                    cases.append(dict(file=file,classes=len(names),accepted=ok))
                records[case]=dict(sha256=key, matches_original_output=True, independent=cases)
            finally:
                ws._scratch.cleanup()
    (folder/'replay.json').write_text(json.dumps(records,indent=2)+'\n')
    print(records)


if __name__ == '__main__':
    asyncio.run(replay(HERE/'typed-index'))
