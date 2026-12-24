import asyncio
import json

import pytest
from test_swarm_graph import Script, write
from test_unified_runtime import config

from src.coding.harness import CodingHarness
from src.harness.uncertainty_graph import Claim, panel
from src.runtime import hitl


def test_filter_data():
    claim = Claim("gate", "f", (), 1, 0, "x", ())
    assert panel("assert f([1, 2]) == 3", claim) == (([[1, 2]], 3),)
    for code in (
        "assert f([x for x in range(10)])==2",
        "assert f(1) == 1\nassert f(1) == 2",
        "assert f(open('x'))==3",
        "assert other(5)==0",
        "assert f(2,3) == 5",
        "assert f([200000]) == 0",
    ):
        assert not panel(code, claim)


BAD = "def count(xs):\n return sum(1 for x in xs if x > 0)"
GOOD = "def count(xs):\n return sum(1 for x in xs if x >= 0)"
WITNESS = "assert count([0,2]) == 2\nassert count([0,0,-1])==2"


def exercise(tmp_path, monkeypatch, proposals, **extra):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    checks = {k: ["python3", f"test_{k}.py"] for k in ("alpha", "beta")}
    (tmp_path / "test_alpha.py").write_text(
        "from alpha import count\nassert count([1]) == 1"
    )
    (tmp_path / "test_beta.py").write_text(
        "from beta import total\nassert total(1) == 2"
    )
    extra.setdefault("swarm_panel_errors", 0)
    cfg = config(
        checks=checks,
        required_checks=list(checks),
        max_total_tokens=65000,
        max_delegates=4,
        **extra,
    )
    model = Script(
        [write("alpha", BAD), write("beta", "def total(x): return x+1")], proposals
    )
    engine = CodingHarness(tmp_path, model=model, config=cfg)
    r = asyncio.run(
        engine.run(
            "Implement alpha.py with count(xs) counting nonnegative integers. Implement beta.py with total(x) returning x+1."
        )
    )
    assert r["status"] == "done", r.get("warnings")
    trace = r["swarm_runtime"]
    assert not r["completion"]["transferable"]
    return r, trace, model.branches, (tmp_path / "alpha.py").read_text()


@pytest.mark.parametrize("channel", ["send", "hold"])
def test_witness_to_sibling(tmp_path, monkeypatch, channel):
    r, trace, packets, answer = exercise(
        tmp_path,
        monkeypatch,
        [WITNESS, GOOD],
        swarm_uncertainty=True,
        swarm_collective=channel,
    )
    assert answer.strip() == GOOD, (trace["claims"], packets)
    assert len(packets) == 2
    assert "draft" not in packets[0] and "draft" not in packets[1]
    assert trace["returned_edges"] == int(channel == "send")
    assert any(e.get("state") == "provisional" for e in trace["claims"])
    assert r["completion"]["disputed"]
    if channel == "send":
        card = packets[1]["possible_issues"]["peer_evidence"]
        assert card["inputs"] == [[[0, 2]], [[0, 0, -1]]]
        assert set(card) == {"actor", "function", "inputs"}
        assert trace["edges"][0]["actor"] != card["actor"]
        assert "inputs" not in json.dumps(trace["claims"])
    else:
        assert not packets[1].get("possible_issues")


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"swarm_uncertainty": True, "swarm_edge_mask": 2},
        {"swarm_uncertainty": True, "swarm_sequential_peer": False},
        {"swarm_uncertainty": True, "max_cost_usd": 0.00001},
    ],
)
def test_abstain(tmp_path, monkeypatch, options):
    r, trace, packets, answer = exercise(tmp_path, monkeypatch, [], **options)
    assert not packets and not trace["edges"] and answer.strip() == BAD
    assert not r["completion"]["disputed"]


@pytest.mark.parametrize(
    "proposals,last",
    [
        (["assert count([1])==1"], "consistent"),
        (["assert count(x)==0"], "no-witness"),
        ([WITNESS, "def count(xs): return 2"], "registered-rejection"),
        ([WITNESS, "def count(xs): return 1"], "no-dominance"),
        ([WITNESS, BAD], "stale-or-duplicate"),
    ],
)
def test_retain(tmp_path, monkeypatch, proposals, last):
    r, trace, _, answer = exercise(
        tmp_path, monkeypatch, proposals, swarm_uncertainty=True
    )
    assert answer.strip() == BAD
    assert last in [e.get("state") for e in trace["claims"]], trace["claims"]
    assert r["completion"]["disputed"] == (len(proposals) > 1)


def test_budget_of_one_wrong_label(tmp_path, monkeypatch):
    r, trace, packets, answer = exercise(
        tmp_path, monkeypatch, [WITNESS], swarm_uncertainty=True, swarm_panel_errors=1
    )
    assert answer.strip() == BAD and len(packets) == 1
    assert trace["claims"][2]["state"] == "insufficient-margin"
    assert not trace["edges"] and r["completion"]["disputed"]


def test_margin_lower_bound():
    import itertools

    from src.harness.uncertainty_graph import margin

    vectors = list(itertools.product([False, True], repeat=3))

    def score(a, y):
        return sum(x == v for x, v in zip(a, y, strict=True))

    for a, b, y, z in itertools.product(vectors, repeat=4):
        before = [x == v for x, v in zip(a, y, strict=True)]
        after = [x == v for x, v in zip(b, y, strict=True)]
        assert margin(before, after, 3 - score(y, z)) <= score(b, z) - score(a, z)
    with pytest.raises(ValueError):
        margin([], [], -1)


def test_advisory_does_not_block_finish_or_override_hard_dispute(tmp_path):
    from types import SimpleNamespace

    from src.coding.swarm_search import SwarmSearch, fingerprint

    search = object.__new__(SwarmSearch)
    search.project = search.experiments = search.contract = None
    search.o = SimpleNamespace(
        ws=SimpleNamespace(changed={"alpha.py"}, file_digest=lambda _: fingerprint(BAD))
    )
    search.disputes = set()
    search.uncertain_candidates = {fingerprint("alpha.py\0" + fingerprint(BAD))}
    assert search.unresolved() and not search.unresolved(include_advisory=False)
    search.mark_disputed(fingerprint(BAD), path="alpha.py")
    assert search.unresolved(include_advisory=False)
