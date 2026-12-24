"""Sanity checks for the transfer fixtures. Do not populate workspaces with solutions."""

import asyncio

import pytest

from experiments.swarm_trials import fresh, run


@pytest.mark.parametrize("case", fresh.CASES)
def test_trial_files(tmp_path, case):
    p = run.setup(tmp_path, case, 3, None)
    assert (tmp_path / p.reference).is_file()
    assert not (tmp_path / p.target).exists()
    if p.domain != "math":
        script = (tmp_path / "public.py").read_text()
        assert fresh.EXTRA[case].strip() not in script
        compile(script + fresh.EXTRA[case], "accept.py", "exec")
    else:
        assert (tmp_path / "Goal.lean").read_text().endswith(fresh.GOAL + "\n")
    for public in (True, False):
        assert not asyncio.run(run.grade(case, 3, None, "", public))["ok"]


@pytest.mark.parametrize("case", ["click", "precision"])
def test_acceptance_only_after_generation(case, monkeypatch):
    calls = []

    async def record(project, root, script):
        calls.append(script)
        return {"ok": False}

    monkeypatch.setattr(fresh.evaluate, "execute", record)
    for public in (True, False):
        asyncio.run(run.grade(case, 3, None, "pass\n", public))
    assert calls[1] == calls[0] + fresh.EXTRA[case]
    assert fresh.EXTRA[case].strip() not in calls[0]


def test_no_lean_placeholders():
    for source in ("  sorry", "  admit", "  axiom x : False", "  native_decide"):
        assert not asyncio.run(run.grade("timing", 3, None, source, False))["ok"]
