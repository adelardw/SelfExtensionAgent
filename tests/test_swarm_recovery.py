import subprocess
import sys

import pytest

from experiments.swarm_structure.demo import example, verify, worker
from src.harness.recovery import Journal, TransientFailure
from src.harness.swarm import Issue, Swarm


def make(tmp_path, run="a", **kwargs):
    opts = {
        "run_id": run,
        "budget": 17,
        "contract": "v1",
        "family": "suite-v1",
        "learn": True,
    }
    return Swarm(
        example().state, journal=Journal(tmp_path / "store"), **(opts | kwargs)
    )


def test_real_exit_in_team_and_completed_replay(tmp_path):
    code = """
import os,sys
from src.harness.swarm import Swarm
from src.harness.recovery import Journal
from experiments.swarm_structure.demo import example,verify,worker
def crash(t):
    if t.actor=='reader':
        os._exit(22)
    return worker(t)
Swarm(example().state,budget=17,journal=Journal(sys.argv[1]),run_id='a',
       contract='v1',family='suite-v1',learn=True).solve(verify,crash)
"""
    assert (
        subprocess.run(
            [sys.executable, "-c", code, str(tmp_path / "store")], check=False
        ).returncode
        == 22
    )
    s = make(tmp_path)
    assert s.used == 5
    turns = []
    assert s.solve(verify, lambda t: turns.append(t.actor) or worker(t))
    assert turns[0] == "reader" and len(turns) == 8 and s.left == 0
    again = make(tmp_path)
    assert again.solve(lambda x: pytest.fail(), lambda x: pytest.fail()) == s.state
    assert again.used == 17 and not again.pending
    assert max(w for w, _ in make(tmp_path, "next").prior.values()) == 1


def test_recall_then_negative_transfer_and_namespace(tmp_path):
    def run(name, good, **kw):
        s = Swarm(
            {"k": "bad"},
            budget=7,
            run_id=name,
            contract=name,
            learn=True,
            family=kw.get("family", "v1"),
            journal=Journal(tmp_path / "store"),
        )

        def checker(x):
            return True if x["k"] == "ok" else Issue(("k",), "conflict")

        def propose(t):
            if t.mode == good:
                return "ok"
            return None

        assert s.solve(checker, propose)
        return s

    assert run("calibration", "reason").used == 6
    warm = run("warm", "reason")
    assert warm.used == 4 and any(e[0] == "recall" for e in warm.events)
    assert run("other", "reason", family="v2").used == 6
    assert run("drift1", "repair").used == 6
    assert run("drift2", "repair").used == 6
    assert run("drift3", "repair").used == 3


def test_mismatch_and_no_unverified_learning(tmp_path):
    first = make(tmp_path, budget=3)
    assert first.solve(verify, worker) is None
    assert make(tmp_path, "new").prior == {}
    for change in ({"contract": "new"}, {"epoch": 2}, {"grants": {}}, {"budget": 18}):
        with pytest.raises(ValueError, match="contract mismatch"):
            make(tmp_path, **({"budget": 3} | change))


def test_transient_and_nonretryable(tmp_path):
    s = make(tmp_path)

    def once(t):
        if not any(e[0] == "retry" for e in s.events):
            raise TransientFailure
        return worker(t)

    assert s.solve(verify, once)
    blocked = make(tmp_path, "denied")
    with pytest.raises(PermissionError):
        blocked.solve(verify, lambda t: (_ for _ in ()).throw(PermissionError()))
    assert blocked.used == 2

    def down(x):
        raise TransientFailure

    assert make(tmp_path, "down").solve(down, worker) is None
    retry = make(tmp_path, "down")
    assert retry.solve(verify, worker) is None and retry.used == 2


def test_stale_writer_rejected(tmp_path):
    a = make(tmp_path)
    b = make(tmp_path)
    assert a.solve(verify, worker)
    with pytest.raises(RuntimeError, match="stale writer"):
        b.solve(verify, worker)
