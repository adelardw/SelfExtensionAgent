import json

import pytest

from experiments.evidence_flow.valid_impact import REPORT, measure, trace


def test_frozen_cards():
    report = measure()
    assert report == json.loads(REPORT.read_text())
    assert report["calls"] == 122
    stats = report["summary"]
    assert stats["delivered"] == 9
    assert stats["solved"] == 0
    assert stats["comparisons"]["draft"]["comparable"] == 0
    assert stats["formats"]["malformed->valid"] == 2
    assert stats["formats"]["valid->missing"] == 1
    assert stats["formats"]["valid->malformed"] == 2
    valid = [r for r in report["transfers"] if r["failures"] is not None]
    assert [(r["task"], r["recipient"], r["reduction"]) for r in valid] == [
        ("slot6", "w4", {"draft": None, "previous": -1, "best": -1}),
        ("slot6", "w7", {"draft": None, "previous": 2, "best": 1}),
    ]
    assert all(r["targets_closed"] is None for r in report["transfers"])


def test_comparable_pair_and_card_provenance():
    task = {"width": 1, "deadline": 2, "rows": [[0, 1, []], [0, 1, []]]}
    card = {"actor": "donor", "peer_passes": [3], "preserve": [4]}
    calls = [
        {"actor": "main", "graded": True, "starts": [0, 0]},
        {"actor": "donor", "graded": True, "starts": [1, 1]},
        {
            "actor": "recipient",
            "graded": True,
            "starts": [0, 1],
            "packet": {"draft": "[0, 0]", "possible_issues": {"peer_evidence": card}},
        },
    ]
    (result,) = trace(task, calls)
    assert result["solved"]
    assert result["targets_closed"] == [3]
    assert result["reduction"] == {"draft": 1, "previous": 1, "best": 1}

    card["peer_passes"] = [4]
    with pytest.raises(ValueError, match="unearned transfer"):
        list(trace(task, calls))
