from itertools import permutations

import pytest

from experiments.swarm_policy.train import credit, evolve, utility
from src.coding.swarm_policy import MODEL, ROLES, contract, decode, graft, portfolio

CFG = {"swarm_policy": "evolved", "backend": "openrouter", "model": MODEL}


def test_shapley_equals_ordered_pivots():
    for mask in range(8):
        hits = {k for i, k in enumerate(ROLES) if mask & (1 << i)}
        expected = credit(hits)
        for k in ROLES:
            assert (
                sum(
                    next((p for p in order if p in hits), None) == k
                    for order in permutations(ROLES)
                )
                / 6
                == expected[k]
            )
        assert sum(expected.values()) == pytest.approx(int(bool(hits)))


def test_evolution_on_contrasting_evidence():
    rows = [{"group": 1, "hits": ["repair"], "bytes": dict.fromkeys(ROLES, 300)}]
    assert utility((ROLES, 3, 3), rows[0]) > utility((ROLES, 0, 3), rows[0])
    plan, details = evolve(rows, 4)
    assert plan[0] == ["repair"] and details["evolved_score"] == details["grid_max"]
    assert evolve([rows[0] | {"hits": []}], 4)[0] == []
    assert evolve(rows, 4) == (plan, details)


def test_profile_never_expands_authority_or_capacity():
    assert portfolio({}, "prediction") is None
    assert portfolio(CFG | {"model": "other"}, "proof") is None
    p = portfolio(CFG, "prediction")
    assert len(p.next_wave(set(), 1)) == 1 and p.next_wave(set(), 0) == ()
    assert p.next_wave(set(ROLES), 3) == ()
    with pytest.raises(ValueError):
        decode(
            {
                "version": 1,
                "model": MODEL,
                "policies": {
                    key: {"waves": [["shell"]], "follow": [], "support": 5}
                    for key in ("general", "proof", "prediction")
                },
            }
        )


def test_contract_keeps_peers_and_filters_incompatible_replies():
    code = "def f(x): return x+17\ndef g(x): return f(x)*2\n"
    assert contract(code, "f and g", "public") is None
    assert contract(code, "g", "public") == {
        "target_function": "g",
        "interfaces": {"g": "x", "f": "x"},
    }
    assert graft(code, code, "g") is None
    assert graft(code, "def g(x,y): return y", "g") is None
    assert graft(code, "def f(x): return 42\ndef g(x): return f(x)", "g") == (
        "def f(x): return x+17\ndef g(x): return f(x)\n"
    )
    assert graft(code, "def g(x): return f(x,2)", "g") is None
