"""Small independent checks. The full offline replay runs via verify.py."""

import json
import random
from itertools import product

import pytest

from . import audit, verify
from . import evaluate as e


def trees(depth):
    yield from range(4)
    if depth:
        children = list(trees(depth - 1))
        yield from product(range(2), children, children)


def brute_score(plan, rows, fee):
    solved, queries = 0, 0
    for features, times in rows:
        t, b = plan, 128
        while isinstance(t, tuple):
            q, no, yes = t
            t = yes if features[q] else no
            b -= fee
            queries += 1
        solved += times[t] <= b
    return solved, -queries


@pytest.mark.parametrize("fee", [0, 1, 16, 64])
def test_exhaustive_against_dp(fee):
    # The other eight questions always return false. Repeated questions
    # and empty branches *are* included by the exhaustive enumerator.
    rng = random.Random(217)
    for _ in range(3):
        features = [(*bits, *([0] * 8)) for bits in product(range(2), repeat=2)] * 2
        times = [rng.choices((1, 61, 97, 103, 127, 128, 129), k=4) for _ in features]
        rows = list(zip(features, times, strict=True))
        score, cost, plan = e.fit(features, times, fee, 2)
        assert brute_score(plan, rows, fee) == (score, -cost)
        assert (score, -cost) == max(brute_score(t, rows, fee) for t in trees(2))


def test_complementary_info_and_expensive_stop():
    features = [(a, b, *([0] * 8)) for a, b in product(range(2), repeat=2)]
    times = [[126 if a ^ b == i else 129 for i in range(4)] for a, b, *_ in features]
    assert e.fit(features, times, 1, 1) == (2, 0, 0)
    assert e.fit(features, times, 1, 2)[:2] == (4, 8)
    assert e.fit(features, times, 2, 2) == (2, 0, 0)
    with pytest.raises(ValueError):
        e.fit(features, times, 65, 2)
    with pytest.raises(ValueError):
        e.fit(features, times[:-1], 1, 2)


def test_online_path_no_counterfactual_lookup(monkeypatch):
    visits = []

    def query(spec, q):
        visits.append(q)
        return q == 3

    monkeypatch.setattr(e, "question", query)
    monkeypatch.setattr(e, "solve", lambda s, a, b: (a == "changed", b))
    assert e.execute({}, (3, (7, 0, 1), (4, 2, 0)), 16) == (1, 2, 2, 128)
    assert visits == [3, 4]


def test_witness_and_elapsed_events():
    s = next(e.solver.fresh())
    for arm in e.ARMS:
        ok, spent = e.solve(s, arm, 100_000)
        assert ok
        assert e.solve(s, arm, spent - 1) == (False, spent - 1)
        assert e.solve(s, arm, spent) == (True, spent)


def test_distinct_inputs():
    e.check_inputs()
    train = list(e.solver.fresh())
    rows = {e.signature(s) for s in train}
    for split, specs in e.generate(train):
        assert len(specs) == {"test": 2400, "shift": 1200}[split]
        for s in specs:
            assert sum(s["weights"]) == s["capacity"] * s["bins"]
            assert e.signature(s) not in rows
            rows.add(e.signature(s))
            assert e.observe(s) == audit.independent_features(s)


def test_stored_audit_and_lean_table():
    stored = json.loads((e.HERE / "audit.json").read_text())
    project = audit.projects()
    assert json.loads(json.dumps(project)) == stored["qwen"]
    assert project["totals"] == [3, 2, 2] and project["union"] == 7
    assert [project[k]["combined"] for k in ("constant", "domain", "case")] == [3, 1, 2]
    source = (e.HERE / "Harness.lean").read_text()
    verify.check_archive(project["rows"], source)
    project["rows"][0]["hits"][1] = 1
    with pytest.raises(ValueError):
        verify.check_archive(project["rows"], source)
    for split in ("train", "test", "shift"):
        for row in stored[split].values():
            assert sum(row["gaps"]) == row["union"] - row["deployed"]
            assert sum(x[-1] for x in row["local_losses"]) == row["gaps"][-1]


def test_train_ties_and_cross_over():
    rows = [{"rep": 0, "hits": [1, 0, 0]}, {"rep": 1, "hits": [0, 0, 1]}]
    stats = audit.by_information(rows, lambda _: 0)
    assert stats["in_sample"] == 1 and stats["combined"] == 0
    assert e.sign_test(0, 0) == 1 and e.sign_test(8, 0) == 2 / 256
