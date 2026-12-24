"""Small-panel exhaustive oracles independent of the analytic cost formulas."""

import asyncio
from collections import Counter
from fractions import Fraction
from itertools import permutations, product

import pytest

from experiments.contrast import audit, cascade, frontier, lazy, report, runtime
from experiments.contrast.select_bank import decide


def test_all_binary_panels():
    vectors = list(product(range(2), repeat=2))
    for rows in product([None, *vectors], repeat=3):
        for truth in vectors:
            target = next((i for i, row in enumerate(rows) if row == truth), None)
            calls, labels, hit = frontier.minimum(rows, truth)
            assert calls == (3 if target is None else target + 1)
            assert hit == (target is not None)
            # Enumerate certificates directly by trying every possible
            # completion of the unknown reference, with all rows visible.
            assert labels == min(
                len(seen)
                for seen in [(), (0,), (1,), (0, 1)]
                if all(
                    next((i for i, row in enumerate(rows) if row == rival), None)
                    == target
                    for rival in vectors
                    if all(rival[j] == truth[j] for j in seen)
                )
            )
            for mode in ("serial", "prefix", "pool", "split"):
                i, cost, queries = cascade.select(
                    3, 2, rows.__getitem__, truth.__getitem__, mode
                )
                assert i == target and calls <= cost <= 3 and labels <= queries <= 2
                if mode == "serial":
                    assert calls == cost
            winner, left = audit.separate(rows, 2, truth.__getitem__)
            if hit:
                assert winner == target
                assert 2 - len(left) < sum(row is not None for row in rows)


def test_lazy_formula_against_permutations():
    for rows in product([None, (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 1)], repeat=3):
        truth = (0, 0, 0)
        strict = [False, True, True]
        for cap in range(1, 4):
            observed = Counter()
            for order in permutations(range(3)):
                seen = set()
                for i, row in enumerate(rows):
                    observed["calls"] += 1
                    if row is None:
                        continue
                    for j in order[:cap]:
                        seen.add(j)
                        if row[j] != truth[j]:
                            break
                    else:
                        observed[
                            "strict" if strict[i] and row == truth else "false"
                        ] += 1
                        break
                else:
                    observed["abstain"] += 1
                observed["labels"] += len(seen)
            predicted = lazy.expected(rows, truth, strict, cap)
            for name in ("strict", "false", "labels", "calls", "abstain"):
                assert predicted[name] == Fraction(observed[name], 6)


def test_one_query_is_blind_to_labels_and_can_choose_minority():
    requests = []
    rows = [[0, 1], [0, 0], [0, 1]]
    assert decide(rows, lambda j: requests.append(j) or [1]) == 1
    assert requests == [1]
    assert decide([None], lambda _: pytest.fail("unnecessary query")) is None
    assert report.signflip([0, 0])["p"] == 1


def test_inconclusive_results_fail_closed():
    with pytest.raises(ValueError):
        cascade.select(1, 1, lambda _: [0], lambda _: None, "serial")
    with pytest.raises(ValueError):
        cascade.select(1, 1, lambda _: [], lambda _: 0, "serial")


@pytest.mark.parametrize("replication", [False, True])
def test_archive_replay(replication):
    root = "replication/" if replication else ""
    key = "replication" if replication else "initial"
    assert report.report(replication) == report.read(root + "report.json")
    assert cascade.replay(replication) == report.read("cascade.json")[key]
    assert frontier.frontier(root) == report.read("frontier.json")[key]
    assert audit.audit(root) == report.read("audit.json")[key]
    assert lazy.replay(root) == report.read("lazy.json")[key]
    assert asyncio.run(runtime.replay(root)) == report.read("runtime.json")[key]


def test_minimax_audit_counting_identity():
    from itertools import combinations

    for n in range(1, 8):
        for d in range(1, n + 1):
            errors = list(map(set, combinations(range(n), d)))
            for h in range(n + 1):
                queries = list(map(set, combinations(range(n), h)))
                rate = audit.survival(n, d, h)
                # Constant miss probability for every fixed placement.
                for wrong in errors:
                    assert sum(wrong.isdisjoint(q) for q in queries) == rate * len(
                        queries
                    )
                # Against uniform errors, each all-agree path of length h
                # attains the lower bound. Shorter paths can only do worse.
                for q in queries:
                    assert sum(q.isdisjoint(w) for w in errors) == rate * len(errors)
                if h:
                    assert audit.survival(n, d, h - 1) >= rate


def test_prospective_decision_seal_and_regrade():
    from experiments.contrast import online_report

    assert online_report.verify() == report.read("prospective/report.json")
