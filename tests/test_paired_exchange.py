import asyncio
import json
from fractions import Fraction
from itertools import product
from types import SimpleNamespace as NS

import pytest

from src.harness.coevolution import GAINS, LOSSES, group_value
from src.harness.failure_feedback import Feedback
from src.harness.recursive import Candidate, Recursive


def test_group_score_neutral_to_replicating_the_same_mixture():
    scores = GAINS | LOSSES
    for a, b in product(scores, repeat=2):
        expected = Fraction(scores[a] + scores[b], 2)
        assert group_value([a, b]) == group_value([b, a] * 4) == expected
        assert group_value([a] * 3) == scores[a]
    assert group_value(["passed", "unknown"]) is None
    assert group_value([]) is None


def graph():
    s = NS(
        checks=["a", "b", "c"],
        contract_checks={},
        path="t.py",
        record=lambda *a, **kw: None,
    )
    r = Recursive(3, depth=2, width=2, exchange="auto")
    r.feedback = Feedback(s)
    return r


def row(r, name, good="", msg="mismatch"):
    f = r.feedback
    bad = set(f.search.checks) - set(good)
    f.search.contract_checks[name] = (set(good), bad)
    for k in sorted(bad):
        f.observe(name, name, k, {"ok": False, "output": msg + k})
    return Candidate(name, name, not bad, msg + max(bad) if bad else "", len(good))


def test_feedback_compares_residual_by_check():
    r = graph()
    initial = row(r, "main")
    c = row(r, "c", "c")
    assert initial.error != c.error and r.feedback.compare(initial, c) == "more_checks"
    assert r.feedback.compare(initial, row(r, "diff", "c", "different")) == "unknown"
    r.feedback.observe(
        "c", "c", "b", {"ok": False, "output": "mismatchb", "truncated": True}
    )
    assert r.feedback.compare(initial, c) == "unknown"


@pytest.mark.parametrize("private", ["none", "peer", "all"])
def test_one_remaining_slot_preserves_boundaries(private):
    r = graph()
    initial = row(r, "main")
    r.shareable = lambda a: (
        private != "all" and not (private == "peer" and a == "secret")
    )
    requests = []

    async def dispatch(parent, jobs):
        requests.append((parent, jobs))
        if len(requests) == 1:
            pair = [row(r, "best", "ac"), row(r, "secret", "b")]
            r.feedback.assess(initial, pair, "pair")
            return pair
        return [row(r, "winner", "abc")]

    assert asyncio.run(r.solve(initial, dispatch, capacity=lambda _: 2)).passed
    assert r.left == 0 and len(requests[1][1]) == 1
    parent, jobs = requests[1]
    packet = jobs[0].context
    assert parent == ("main" if private == "all" else "best")
    if private != "none":
        assert "secret" not in json.dumps(packet)
    if private == "none":
        peer = packet["possible_issues"]["peer_evidence"]
        assert peer["peer_passes"] == [1] and peer["preserve"] == [0, 2]
    if private == "all":
        assert packet["draft"] == "main"


def test_exact_probes_recover_every_six_digit_target():
    from experiments.paired_exchange.finite import resolve

    for target in product("012", repeat=6):
        probes = [(d * 6, [i for i, t in enumerate(target) if t != d]) for d in "01"]
        assert resolve("012", 6, probes) == target
    assert resolve("abcd", 2, [("ab", [1]), ("bc", [0, 1]), ("dd", [0, 1])]) == (
        "a",
        "a",
    )


def test_probe_abstention():
    from experiments.paired_exchange.finite import resolve

    for probes in ([("0", [0])], [("0", None)], [("0", []), ("1", [])], [("0", [1])]):
        with pytest.raises(ValueError):
            resolve("012", 1, probes)


def test_examples_never_execute_or_accept_conflicting_expectations():
    from experiments.paired_exchange.selection import examples

    assert examples("f(5) -> 4\n>>> f(6) == 8\nassert f(5) == 4", "f") == [
        [[5], 4],
        [[6], 8],
    ]
    assert examples("f(1) ==> 2\nf(1) -> 3", "f") == []
    assert examples('f(other()) == 3\nf(2) -> eval("1")\nf(n) -> 5', "f") == []


def test_paired_contrast_sums_models_before_sign_test():
    from experiments.paired_exchange.report import compare

    result = compare(
        {
            "a": {(1, 0): True, (1, 1): False, (2, 0): True, (2, 1): True},
            "b": {(1, 0): False, (1, 1): True, (2, 0): False, (2, 1): False},
        },
        "a",
        "b",
    )
    assert result["wins"] == 3 and result["losses"] == 1
    assert result["task_sign_p"] == 1


def test_planner_transfers_every_complementary_ternary_pair_in_both_orders():
    from experiments.paired_exchange.run import plan

    async def exhaustive():
        count = 0
        for target in product("012", repeat=6):
            if not {"0", "1"} <= set(target):
                continue
            for order in ("01", "10"):
                seeds = [
                    {
                        "source": d * 6,
                        "failed": [i for i, t in enumerate(target) if t != d],
                    }
                    for d in order
                ]
                packet = await plan({"base_input": range(6)}, seeds)
                parent = packet["parent"]["draft"][0]
                donor = order[1 - order.index(parent)]
                peer = packet["peer"]
                assert peer["peer_passes"] == [
                    j for j, t in enumerate(target) if t == donor
                ]
                assert peer["preserve"] == [
                    j for j, t in enumerate(target) if t == parent
                ]
                count += 1
        return count

    assert asyncio.run(exhaustive()) == 2 * (3**6 - 2 * 2**6 + 1)
