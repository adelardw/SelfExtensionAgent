"""Audit frozen controls and pairings without running code from trial submissions."""

import json
from pathlib import Path

from experiments.repair_compact import report


def test_repair_series(capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["report"])
    report.main()
    reconstructed = json.loads(capsys.readouterr().out)
    assert reconstructed == json.loads(
        Path(report.__file__).with_name("report.json").read_text()
    )
    assert set(reconstructed) == {"pilot", "holdout", "defaults"}
    seen = set()
    for trial in reconstructed.values():
        arms = trial["arms"]
        assert set(arms) == {"previous", "solo", "recursive"}
        assert all(v["n"] == 6 for v in arms.values())
        cases = set(arms["recursive"]["by_case"])
        assert len(cases) == 3 and not cases & seen
        seen.update(cases)
        for baseline in ("previous", "solo"):
            assert not arms[baseline]["representations"]
            assert not arms[baseline]["local_proof"]
            assert not trial["comparisons"][baseline]["met"]
    assert not reconstructed["defaults"]["arms"]["recursive"]["representations"].get(
        "patch"
    )
