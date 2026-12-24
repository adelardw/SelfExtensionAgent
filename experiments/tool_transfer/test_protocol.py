"""Offline accounting checks. No cloud requests and no candidate execution."""
import json
from pathlib import Path
import tempfile

import pytest

from . import report, run
from .index_tasks import FILES, indexing

ROOT = Path(__file__).parent


@pytest.mark.parametrize('name', ['pilot','bounded','thinking','index','typed-index',
                                  'typed-features','optional-index','optional-features','warm'])
def test_observed_transfers_and_budget(name):
    folder = ROOT/name
    rows = report.read(folder)
    protocol = json.loads((folder/'manifest.json').read_text())
    summary = json.loads((folder/'summary.json').read_text())
    assert len(rows)==len(run.CASES)*5
    for (case,label),row in rows.items():
        row['accept'] = summary['per_project'][case][label]['accept']
        assert row['mode'] == {'direct':'off','seed':'project'}.get(label,label)
        if label in protocol.get('imported',{}):
            original = ROOT/protocol['imported'][label]/f'{case}-{label}.json'
            assert (folder/original.name).read_bytes() == original.read_bytes()
    for arm,path in run.PATHS.items():
        totals = report.totals([rows[c,k] for c in run.CASES for k in path])
        assert all(totals[k]==v for k,v in summary[arm].items())
    assert summary['physical']['n'] == protocol['physical_runs']
    assert summary['physical']['cost'] <= protocol['cap_usd']


def test_task_boundaries():
    for case in FILES:
        for builder in (run.assignment,indexing):
            for stage in (1,2):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    p,extra = builder(root,case,stage)
                    public = (root/'public.py').read_text()
                    assert not (root/p.target).exists() and (root/p.reference).is_file()
                    assert extra and extra not in public and extra not in p.goal
                    compile(public+extra,'checks','exec')


def test_same_limits():
    for suite in ('index','features'):
        implicit = run.manifest(suite=suite,optional=True)
        prompted = run.manifest(suite=suite)
        assert implicit['config']==prompted['config']
        assert implicit['config']['provider_only']==['primeintellect/bf16']
        assert implicit['config']['model']=='qwen/qwen3.5-9b'
        assert implicit['config']['max_delegates']==0


def test_replay_receipts_match_seed():
    receipts = json.loads((ROOT/'typed-index/replay.json').read_text())
    assert set(receipts)==set(FILES)
    for case,record in receipts.items():
        for series in ('typed-index','warm'):
            row=json.loads((ROOT/series/f'{case}-project.json').read_text())
            reused = [a['receipt']['sha256'] for a in row['actions']
                      if a['action']=='use_tool' and a['ok'] and a['receipt']['reused']]
            assert record['sha256'] in reused
        assert record['matches_original_output']
        assert {x['file'] for x in record['independent'] if x['accepted']}==set(FILES[case][2:])
