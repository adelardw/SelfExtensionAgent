from itertools import combinations
from types import SimpleNamespace as NS

from test_branch_archive import harness, result

from src.harness.case_witness import observed, select
from src.harness.repair_ledger import measurement, sample


def test_exhaustive_maximum_over_cases():
    labels = "abcd"
    catalog = dict(zip(labels, labels, strict=True))
    masks = [set(x) for r in range(5) for x in combinations(labels, r)]
    for bad in masks[1:]:
        current = measurement(result(*bad))
        for prior in (masks[:5], masks[5:10], masks, [bad]):
            history = [measurement(result(*x)) for x in prior]
            picked = select(current, history, catalog)
            keys = {x["example"] for x in picked}
            assert 1 <= len(keys) <= 2 and keys & bad
            assert select(current, history[::-1] * 3, catalog) == picked

            def cover(ks, bad=bad, prior=prior):
                return sum(bool((x ^ bad) & ks) for x in prior)

            assert cover(keys) == max(
                cover(x) for x in masks if x & bad and len(x) <= 2
            )


def test_pytest_only_explicit_failures_and_safe_examples(monkeypatch):
    x = sample("FAILED file::case - err\n1 failed, 1 passed in 1.01s", passed=False)
    assert select(x, [], {"file::case": "assert f(1)", "other": "assert f(2)"}) == (
        {"example": "assert f(1)", "passed": False},
    )
    monkeypatch.setenv("EXAMPLE_SECRET", "invalid-example-value")
    for value in ("invalid-example-value", "", None, 1, "x" * 241, "x\ny"):
        assert not select(x, [], {"file::case": value})


def test_visibility_stability_and_revision():
    f = harness()
    f.search.joint.witnesses = True
    f.search.o = NS(
        ws=NS(public_case_examples={"unit": dict(zip("abcd", "abcd", strict=True))})
    )
    f.screen("main", "draft", "unit", result("a", "b", "c"))
    f.screen("private", "other", "unit", result("a", "b"))

    def inspect():
        return [v["example"] for v in observed(f, "draft", "repair")]

    assert inspect() == ["a", "d"]
    f.allowed = lambda actor: True
    assert inspect() == ["c", "d"]
    f.incomplete.add("other")
    assert inspect() == ["a", "d"]
    f.ledger.unstable.add("unit")
    assert not inspect()


def test_fixed_control_has_the_same_observation_budget():
    values = {k: "test " + k for k in "abcd"}
    x = measurement(result("d"))
    assert [v["example"] for v in select(x, [], values, fixed=True)] == [
        "test a",
        "test b",
    ]
    assert [v["example"] for v in select(x, [], values)] == ["test d", "test a"]
    assert not select(x, [], {"a": "unrelated"})


def test_unambiguous_imperative_with_incidental_nouns():
    from src.harness.swarm_evidence import focus_body

    module = (
        "FILE util.py (EOF)\ndef pack(x):\n    return x\ndef order(x):\n    return 0"
    )

    def focus(goal):
        return focus_body(module, goal, "util.py", resolve=True, compact=True)

    for goal in (
        "Repair pack. Keep the original order.",
        "Fix pack on streams. Preserve the z-order of inputs.",
    ):
        assert "def pack" in focus(goal)
    for goal in (
        "Repair pack. Update the original order.",
        "Repair pack and the original order.",
        "Repair pack. Inspect order().",
        "Repair pack. Preserve `order`.",
        "Repair pack. Fix order for streams.",
        "Fix pack.order().",
        "Repair pack. Keep the new order() of inputs.",
        "Repair pack or order.",
    ):
        assert focus(goal) is None
