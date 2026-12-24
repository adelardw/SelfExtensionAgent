import asyncio
from types import SimpleNamespace as NS

import pytest
from test_swarm_graph import Lab, Script, check, run, write

from src.coding.control import SessionControl
from src.coding.swarm_search import SwarmSearch
from src.harness.discovery import Discovery, Domain, invariant, panel, select, threshold
from src.runtime import hitl

TASK = "ranges.py pack(items,t) coalesces half-open ranges separated by at most t."
ROWS = ["assert pack([(1,4),(7,8)],3) == [(1,8)]", "assert pack([],0) == []"]


@pytest.fixture(autouse=True)
def auto(monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})


@pytest.mark.parametrize(
    "task,rows",
    [
        (TASK.replace("at most", "at least"), ROWS),
        (TASK.replace(" t.", " u."), ROWS),
        ("Never do this: " + TASK, ROWS),
        (TASK + TASK, ROWS),
        (TASK, ROWS + ["assert pack([(1,4),(9,10)],3) == [(1,10)]"]),
        (TASK, [ROWS[0], "assert pack(build(),1) == []"]),
        (TASK.replace(".", " unless the list is short."), ROWS),
    ],
)
def test_unsupported_is_not_an_oracle(task, rows):
    assert threshold("ranges.py", task, rows) is None


def test_strict_boundary():
    d = threshold(
        "ranges.py",
        TASK.replace("at most", "less than"),
        [ROWS[0].replace("],3", "],4"), ROWS[1]],
    )
    assert d.reference([(1, 4), (8, 9)], 4) == [(1, 4), (8, 9)]
    assert d.reference([(1, 4), (7, 9)], 4) == [(1, 9)]
    assert all(row not in d.seeds for row in panel(d))


def test_permutation_preserves_multiplicity_and_requires_agreement():
    rows = ["assert score([1,1,2,3]) == 7"]
    task = "score is permutation invariant."
    spec = invariant("score.py", task, rows)
    assert all(
        sorted(xs) == [1, 1, 2, 3] and spec.reference(xs) == 7 for (xs,) in panel(spec)
    )
    assert invariant("score.py", task, rows + ["assert score([3,1,1,2]) == 8"]) is None


def test_disagreement_balances_partitions_before_cost():
    inputs = [(0,), (2000,), (30,)]
    assert select(inputs, "xxx", "yyy", ["xyx", "xxx"]) == 1
    assert select(inputs, "xxx", "xyy", []) == 2
    assert select(inputs, "xxx", "xxx", ["yyy"] * 4) is None


def setup_search(root, observe):
    ctl = SessionControl()
    ctl.execution = "auto"
    domain = Domain("target.rs", "square", ((2,),), lambda x: x * x, observe)
    ws = NS(
        root=root,
        path=lambda p: root / p,
        changed={"target.rs"},
        revision=1,
        experiment_domains={"unit": domain},
    )
    (root / domain.path).write_text("candidate")
    owner = NS(
        control=ctl,
        ws=ws,
        harness=NS(config={}),
        scheduler=NS(nodes={"main": NS(tools={"read"})}),
        supervisor=NS(event=lambda *a, **kw: None),
    )
    s = SwarmSearch(owner, "adaptive")
    s.verification = True
    s.experiments = Discovery.bind(s, "", ["unit"])
    return s


def live(s):
    return asyncio.run(
        s.experiments.live(s, "unit", {"ok": True, "case_outcomes": {"a": True}})
    )


def test_independent_repeat_and_no_subject_text(tmp_path):
    async def observe(d, source, inputs):
        return ["spoof"] * len(inputs)

    s = setup_search(tmp_path, observe)
    result = live(s)
    assert (
        not result["ok"]
        and "square" in result["output"]
        and "spoof" not in repr(result)
    )
    assert "case_outcomes" not in result
    assert s.rep_left == 30 and s.disputes and s.experiments.hints
    assert len(s.experiments.history) == 1
    s.rep_left = 0
    assert not live(s)["ok"]
    s.o.harness.config["swarm_discovery"] = False
    assert not Discovery.bind(s, "", ["unit"])


@pytest.mark.parametrize(
    "mode", ["steered", "unstable", "timeout", "short", "budget", "paused"]
)
def test_abstain_without_green_credit(tmp_path, mode):
    async def observe(d, source, inputs):
        if mode == "steered":
            s.o.control.pending.append(1)
        if mode == "timeout":
            raise TimeoutError
        if mode == "short":
            return []
        return [len(inputs) if mode == "unstable" else 9] * len(inputs)

    s = setup_search(tmp_path, observe)
    if mode == "budget":
        s.rep_left = 1
    if mode == "paused":
        s.o.control.pause = True
    result = live(s)
    assert (
        result["ok"] and result["swarm_disputed"] and s.unresolved() and not s.disputes
    )
    assert not s.experiments.hints and not s.experiments.history


def test_check_changed_artifact(tmp_path):
    async def observe(d, source, inputs):
        (tmp_path / d.path).write_text("changed")
        return [x * x for (x,) in inputs]

    result = live(setup_search(tmp_path, observe))
    assert not result["ok"] and "Changed" in result["output"]


@pytest.mark.parametrize("initial_pass", [True, False])
def test_owner_receives_counterexample_then_repairs(
    tmp_path, monkeypatch, initial_pass
):
    monkeypatch.setattr(
        Lab,
        "experiment_domains",
        {"unit": Domain("unit.py", "unit", ((3,),), lambda x: x + 1)},
        raising=False,
    )

    async def public(self, name, network=False):
        ok = initial_pass or "x+1" in (self.root / "unit.py").read_text()
        return {"ok": ok, "output": "pass" if ok else "mismatch"}

    monkeypatch.setattr(Lab, "snapshot_check", public)
    bad = "def unit(x): return 4\n"
    model = Script(
        [
            write("unit", bad),
            check("unit"),
            ("edit", {"path": "unit.py", "old": "return 4", "new": "return x+1"}),
            check("unit"),
        ]
    )
    engine, _ = run(
        tmp_path, model, ["unit"], "Create unit.py.", swarm_policy="recursive"
    )
    assert "counterexample" in repr(model.packets)
    assert "unit" in engine.workspace.passed
    assert "x+1" in (tmp_path / "unit.py").read_text()
