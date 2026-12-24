"""Re-check the saved functions against fresh class lists, with no LLM access."""
import importlib.util
import json
import shutil
import sys

import pytest

from experiments.swarm_trials.audit import ROOT, read
from experiments.tool_transfer.index_tasks import FILES, classes, indexing
from src.coding.harness import Workspace
from src.coding.project_tools import ProjectTools, digest, validate
from src.runtime import hitl, run_context


@pytest.mark.skipif(not importlib.util.find_spec('quickjs') or not shutil.which(
    'sandbox-exec' if sys.platform == 'darwin' else 'bwrap'), reason='optional sandbox or JS runtime absent')
@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(FILES))
async def test_reused_function_on_two_other_modules(case, tmp_path):
    folder = ROOT / 'helpers_run'
    seed = read(folder / f'{case}-seed.json')
    follow = read(folder / f'{case}-project.json')
    body, = seed['exported']
    spec = json.loads(body)
    validate(spec)
    key = digest(spec)
    assert seed['public'] and seed['status'] == 'done' and spec['name'] in seed['tools']['saved']
    event, = follow['tools']['events']
    assert event['action'] == 'use_tool' and event['reused'] and event['sha256'] == key
    with run_context.request_scope('replay', 'trial'):
        hitl.set_work_mode('auto')
        indexing(tmp_path, case, 2)
        store = ProjectTools(tmp_path, 'project')
        (tmp_path/'.sea/project-tools'/store.owner/(key+'.json')).write_text(body)
        ws = Workspace(tmp_path, tmp_path/'.sea/validation', {})
        try:
            ws.project_tools = ProjectTools(tmp_path, 'project')
            for path in FILES[case][2:]:
                names = classes(tmp_path/case/path)
                probe = list(reversed(names)) + names[:3] + ['_Private', 'Double', 'Double', 'double']
                result = await ws.execute('use_tool', {'name':spec['name'], 'data':probe})
                assert result['ok'] and result['project_tool']['reused']
                assert json.loads(result['output']) == sorted({n for n in probe if not n.startswith('_')})
        finally:
            ws._scratch.cleanup()
