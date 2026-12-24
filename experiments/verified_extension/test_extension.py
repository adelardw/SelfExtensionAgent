"""Fast checks, including negative controls. Full replay is in verify.py."""

import json
from itertools import combinations_with_replacement, islice, product

import pytest

from . import audit, rescue, search, symbols
from .controller import BreakEven, Outcome, deploy, select


def test_rejection_pays_for_every_trial_and_does_not_rerank():
    history = []

    def trial(task, action, _cap):
        history.append((task, action))
        return Outcome(task == action, 2)

    result = select([1, 1, 2, 2], 0, [1, 2], trial, cap=3, budget=28)
    assert result.action == 0 and result.status == "rejected"
    assert result.bill == 20 and result.nominee == 0
    assert history == [(1, 1), (1, 1), (1, 2), (1, 2), (2, 0), (2, 0), (2, 1), (2, 1)]
    history.clear()
    assert select([1, 1, 2, 2], 0, [1, 2], trial, cap=3, budget=27).status == "skipped"
    assert not history
    assert select([1, 1, 1, 1], 0, [1, 2], trial, cap=3, budget=28).action == 1


def test_rollover_never_uses_future_credit():
    def run(row, _action, cap):
        return Outcome(row <= cap, min(row, cap))

    tasks = [9, 1, 9, 10]
    paid = list(deploy(tasks, None, run, budget=20, bill=4, carry=True))
    assert [c for c, _ in paid] == [4, 4, 7, 4]
    assert sum(o.spent for _, o in paid) + 4 == 20
    assert all(o.spent == 0 for _, o in deploy(tasks, None, run, budget=5, bill=5))
    with pytest.raises(ValueError):
        list(deploy(tasks, None, lambda *_: Outcome(True, 42), budget=20))


def test_account_and_protection():
    acc = rescue.Account()
    with pytest.raises(ValueError):
        acc.settle(Outcome(False, 2), Outcome(True, 1))
    with pytest.raises(ValueError):
        acc.settle(Outcome(True, 1), Outcome(True, 1))
    acc.settle(Outcome(True, 1))
    acc.charge(50)
    acc.settle(Outcome(False, 128), Outcome(True, 77))
    assert acc.credit == 0 and acc.spent == 256
    with pytest.raises(ValueError):
        acc.charge(1)
    with pytest.raises(ValueError):
        rescue.simulate([], "unknown", [])


def test_no_generated_code_and_invalid_assignments():
    s = {"capacity": 3, "bins": 2, "weights": [1, 2, 1, 2]}
    with pytest.raises(ValueError):
        search.Recipe("other", "bare")
    with pytest.raises(ValueError):
        rescue.take(s, iter([[0, 1, 0, 1]]), 3)
    assert not search.verify(s, [True, True, 0, 0])
    assert not search.verify(s, [0, 0])
    assert search.verify(s, [0, 0, 1, 1])
    with pytest.raises(ValueError):
        audit.lean_input([{"weights": [1], "bins": "1", "capacity": 1, "answer": [0]}])


def test_solver_against_brute_force_small_inputs():
    # Exhaust both solvable and unsatisfiable examples, including repeated weights.
    for n in range(2, 7):
        for weights in combinations_with_replacement(range(1, 5), n):
            if sum(weights) % 2:
                continue
            cap = sum(weights) // 2
            spec = {"weights": weights, "bins": 2, "capacity": cap}
            possible = any(
                sum(w for w, x in zip(weights, bits, strict=True) if x) == cap
                for bits in product(range(2), repeat=n)
            )
            for exact in (True, False):
                answer = next(
                    (x for x in rescue.bins(spec, exact) if x is not None), None
                )
                assert (answer is not None) == possible
                if possible:
                    assert search.verify(spec, answer)


def test_independent_old_costs():
    for s in islice(search.old.solver.fresh(), 36):
        for a in search.old.ARMS:
            for cap in (1, 41, 127, 256):
                ok, c = search.old.solve(s, a, cap)
                assert audit.original_cost(s, a, cap) == (c if ok else None)


def test_two_fresh_batches_no_overlap():
    rescue.check_design()
    seen = search.previous()
    for module in (search, rescue):
        for _, rows in module.cohorts():
            assert len(rows) == 4096
            sig = {search.old.signature(s) for s in rows}
            assert len(sig) == len(rows) and seen.isdisjoint(sig)
            seen.update(sig)


def test_learning_is_causal_and_uses_immutable_references(monkeypatch):
    s = next(search.old.solver.fresh())
    # Over 128 items would be expensive. Use a short fake stream for controlled exhaustion.
    rows = [{**s, "ident": i} for i in range(360)]

    def incumbent(row, _tree):
        if row["ident"] < 32:
            yield from [None] * 128
        else:
            yield [0]

    monkeypatch.setattr(search, "incumbent", incumbent)
    monkeypatch.setattr(search, "verify", lambda *_: True)

    def learn(failures, menu, _tree):
        assert [x["ident"] for x in failures] == list(range(32))
        with pytest.raises(TypeError):
            failures[0]["weights"][0] = 1
        return "resume", {"bill": rescue.reserve(menu)}

    monkeypatch.setattr(rescue, "learn", learn)
    before = rescue.simulate(rows, "expand", [])
    assert (
        before["training"]["after"]
        == 32 + (rescue.reserve(rescue.LEARN["expand"]) + 125) // 126
    )
    assert before["hits"] == len(rows) - 32
    more = rescue.simulate(rows + rows, "expand", [])
    assert (
        more["labels"].startswith(before["labels"])
        and more["training"] == before["training"]
    )


def test_online_bound_variable_prices():
    for price in range(1, 10):
        for savings in product((0, 1, 4, 12), repeat=4):
            policy = BreakEven(price)
            paid = 0
            for x in savings:
                if policy.should_build(x):
                    paid += price
                    break
                paid += x
            opt = min(sum(savings), price)
            assert opt <= paid <= min(2 * opt, 2 * price - 1)


def test_lookup_rebuild_and_duplicate_symbols():
    src = symbols.Snapshot(
        "scope",
        (
            ("a.py", b"class A: pass\nasync def q(): pass"),
            ("b.py", b"def q(): pass\nclass B:\n def q(self): pass"),
        ),
    )
    assert symbols.build(src) == symbols.reference(src)
    tool = symbols.Symbols("build")
    assert tool.lookup(src, "q") == (("a.py", 2), ("b.py", 1))
    assert tool.lookup(src, "missing") == ()
    with pytest.raises(TypeError):
        tool.data["q"] = ()
    changed = symbols.Snapshot("scope", (("a.py", b"class A: pass"),))
    assert tool.lookup(changed, "q") == ()
    assert tool.spent == 9
    with pytest.raises(ValueError):
        symbols.Snapshot("scope", (("a.py", bytearray(b"")),))


def test_failed_validation_reverts_to_direct(monkeypatch):
    original = symbols.build
    snap = symbols.Snapshot("p", (("x.py", b"class X: pass\nclass Y: pass"),))
    tool = symbols.Symbols("build")
    monkeypatch.setattr(symbols, "build", lambda _: {"wrong": ()})
    assert tool.lookup(snap, "X") == (("x.py", 1),)
    assert tool.blocked and tool.data is None and tool.spent == 3
    assert tool.lookup(snap, "Y") == (("x.py", 2),) and tool.spent == 4
    monkeypatch.setattr(symbols, "build", original)
    fresh = symbols.Snapshot("q", snap.files)
    assert tool.lookup(fresh, "Y") == (("x.py", 2),) and not tool.blocked


def test_frozen_labels():
    report = json.loads((search.HERE / "rescue.json").read_text())
    for name in ("main", "shift"):
        row = report[name]
        data = row["runs"]
        initial = data["first"]
        for arm in data.values():
            assert arm["credit"] + arm["spent"] == 128 * 4096
            assert arm["hits"] == initial["hits"] + arm["additional"]
            assert search.relative(arm["labels"], initial["labels"])["losses"] == 0
            assert (
                arm["outside"]
                == search.relative(arm["labels"], row["union256"])["wins"]
            )
