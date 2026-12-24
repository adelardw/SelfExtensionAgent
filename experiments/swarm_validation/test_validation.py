"""Offline regression checks for the protocol and all frozen receipts."""

import asyncio
import json
from itertools import product
from unittest.mock import patch

import pytest

from . import adder, audit, choice, portfolio, run, split
from .frontier import frontier
from .tasks import build, check, replay


def test_replay():
    assert asyncio.run(audit.audit()) == audit.load(run.HERE / "summary.json")


def test_two_oracles_exhaustive_on_tiny():
    for key in ("tiny1", "tiny2"):
        task, witness = build(key)
        for starts in product(range(task["deadline"]), repeat=len(witness)):
            assert (not check(task, list(starts))) == replay(task, list(starts))
        for bad in (
            None,
            [],
            witness[:-1],
            [False] * len(witness),
            [1.0] * len(witness),
        ):
            assert check(task, bad) and not replay(task, bad)


def test_frontier_preserves_feasible_witnesses():
    tasks = dict(portfolio.instances()) | dict(split.instances())
    with patch.dict(run.SPECS, portfolio.NEW | split.NEW):
        for name, task in tasks.items():
            ref = build(name)[1]
            prefix = ()
            for i in range(task["deadline"]):
                move = tuple(j for j, t in enumerate(ref) if t == i)
                assert move in frontier(task, prefix)[1]
                prefix += (move,)
            assert frontier(task, prefix) == (ref, [])


def test_partial_elimination_is_not_an_impossibility_proof():
    task, _ = build("tiny1")
    _, options = frontier(task, ())
    assert len(options) > 1
    dead = {(options[0],)}
    portfolio.reduce_dead(task, dead)
    assert () not in dead


def test_mechanism_and_tamper_detection():
    fn = choice.OUT / "q9-pipeline3-mesh.json"
    r = audit.load(fn)
    prefix = audit.load(choice.OUT / "q9-pipeline3-prefix.json")
    task = build("pipeline3")[0]
    stats = asyncio.run(audit.verify_tape(task, r, prefix, True))
    assert stats["changed"] == ["node5"]
    assert stats["terminal_depth"] == 3 and r["ok"]
    r["tape"][-1]["received"] = []
    with pytest.raises(ValueError, match="branch replay"):
        asyncio.run(audit.verify_tape(task, r, prefix, True))


def test_no_hidden_measurement_or_answer_in_isolated_menu():
    net = audit.load(adder.OUT / "networks.json")["results"]
    tape = audit.load(adder.FOLDER / "q9-260-both.json")["tape"][:7]
    menus = []
    for arm in adder.ARMS:
        _, edges, msg = adder.request(net, 260, arm, 7, tape)
        data = json.loads(msg[-1]["content"])
        menus.append(data.pop("choices"))
        if arm == "isolated":
            assert not data["observed"] and not edges
        if arm == "both":
            assert len(edges) == 7 and set(edges.values()) == {"return"}
    assert all(m == menus[0] for m in menus)


def test_untrusted_rtl_never_interpolated():
    with pytest.raises(ValueError):
        adder.circuit((2, "unknown", "linear", 0))


def test_budget_or_model_tamper_fails():
    row = audit.load(run.HERE / "panel/q9-tiny1-auto.json")
    with pytest.raises(ValueError, match="endpoint"):
        audit.verify_calls(row, "m3")
    row["calls"] *= 10
    with pytest.raises(ValueError, match="calls"):
        audit.verify_calls(row, "q9")


def test_recovery_rechecks_cover_all_public_successes():
    from . import genes

    repeated = audit.load(genes.ROOT / "recheck.json")
    cells = audit.load(run.HERE / "summary.json")["genes"]["by_state"]
    expected = {}
    for case, model, arm in genes.jobs():
        path = genes.path(genes.ROOT, case, model, arm)
        entry = cells[f"{model}-{case}"][arm]
        if entry["public"]:
            expected[path.name] = (audit.load(path)["final"], entry["verified"])
    assert len(expected) == 21
    assert {
        k: (r["artifact"], r["status"] == "passed") for k, r in repeated.items()
    } == expected


def test_receipt_inventory():
    import hashlib

    actual = [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(run.HERE)}"
        for path in sorted(run.HERE.rglob("*.json"))
    ]
    assert actual == (run.HERE / "receipts.sha256").read_text().splitlines()


def test_nested_exchange_witness():
    row = audit.load(run.HERE / "panel/m3-pipeline1-both.json")
    stats = asyncio.run(audit.verify_graph(build("pipeline1")[0], row))
    assert stats["depth"] == 3
    assert stats["siblings"] == 1 and stats["cross_level_peer"] == 2
    assert stats.get("peer_between_groups", 0) == 0
    assert stats["nested_exchange_and_return"] == 1
    assert stats["nested_exchange_and_return_solved"] == 0
