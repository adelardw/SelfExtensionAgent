import json
from itertools import product

import pytest

from experiments.swarm_decision.audit import HERE, audit, ceiling, index, read


def test_frozen_projections():
    result = audit()
    assert result == json.loads((HERE / "summary.json").read_text())
    for r in result["series"].values():
        assert r["best_per_pair"] == r["hold"]["accepted"] + r["wins"]
        assert r["best_per_pair"] == r["send"]["accepted"] + r["losses"]
        assert r["best_per_pair"] - r["best_constant"] == min(r["wins"], r["losses"])
        assert r["best_constant"] <= r["best_by_model"] <= r["best_per_pair"]
        assert r["best_constant"] <= r["best_by_case"] <= r["best_per_pair"]
    assert (
        result["series"]["repair_impact/trace"]["send"]["with_report_at_proposal"]
        is None
    )
    assert result["series"]["seven/recheck/transfer"]["send"]["passed_both_checks"] == 2
    assert result["series"]["seven/recheck/transfer"]["send"]["accepted"] == 1
    assert result["separate_replay"]["same_final_hash"] == 20
    corrected = result["separate_context_search"]["post_hoc_type"]
    assert (corrected["best_constant"], corrected["best_by_block"]) == (1, 2)


@pytest.mark.parametrize(
    "defect", ["prefix", "missing", "duplicate", "limits", "verdict"]
)
def test_reject_broken_pairing(defect):
    rows = read("acceptance_kernel/repair")
    if defect == "prefix":
        rows[0]["prefix"] = "unmatched"
    elif defect == "missing":
        rows.pop()
    elif defect == "duplicate":
        rows.append(rows[0])
    elif defect == "limits":
        rows[0]["budget"]["main_floor"] -= 1
    else:
        rows[0]["accepted"] = True
    with pytest.raises(ValueError):
        index(rows)


def test_refinement_matches_exhaustive_choice_on_all_four_pair_tables():
    _, pairs = index(read("acceptance_kernel/repair"))
    for bits in product([False, True], repeat=8):
        for i, p in enumerate(pairs):
            p["send"]["accepted"], p["hold"]["accepted"] = bits[2 * i : 2 * i + 2]
        models = sorted({p["hold"]["model"] for p in pairs})
        oracle = max(
            sum(p[choice[models.index(p["hold"]["model"])]]["accepted"] for p in pairs)
            for choice in product(["hold", "send"], repeat=2)
        )
        assert oracle == ceiling(pairs, ("model",))
        assert oracle >= ceiling(pairs, ())
        assert oracle <= ceiling(pairs, ("model", "case"))
