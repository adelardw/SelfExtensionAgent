import asyncio
from copy import deepcopy

import pytest

from . import audit, repair_trial
from .run import HERE, read


def test_reproduces_aggregate_from_cloud_receipts():
    assert audit.evaluate() == read(HERE / "summary.json")


def test_rejects_counterfeit_solution():
    spec = read(HERE / "panel/plan.json")
    row = deepcopy(read(HERE / "panel/q9-slot1-flow.json"))
    row.update(answer=[0] * 4, ok=True)
    with pytest.raises(ValueError, match="replay mismatch"):
        audit.verify_result(
            row, spec["tasks"]["slot1"], "q9", "slot1", "flow", row["plan"]
        )


def test_limited_repair_replay():
    assert asyncio.run(repair_trial.audit()) == read(HERE / "repair_summary.json")


def test_local_first_receipts():
    from . import first

    assert asyncio.run(first.audit()) == read(HERE / "first_summary.json")


def test_offline_transfer():
    from . import transfer

    assert asyncio.run(transfer.evaluate()) == read(HERE / "transfer.json")


def test_classification_of_all_public_successes():
    from .run import jobs

    stored = read(HERE / "diagnosis.json")
    labels = read(HERE / "grades.json")["checks"]
    expected = {}
    for task, model, arm in jobs():
        key = f"{task}-{model}-{arm}"
        trial = read(HERE / "runs" / f"{key}.json")
        if trial["public"]:
            expected[key] = (trial["final"], labels[task][trial["final"]]["ok"])
    assert expected == {
        key: (item["digest"], item["outcome"] == "verified")
        for key, item in stored["by_cell"].items()
    }


def test_recompute_delivered_labels():
    from . import impact

    assert impact.measure() == read(HERE / "impact.json")
