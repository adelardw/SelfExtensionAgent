import json
import shutil

import pytest

from .report import ROOT, summarize


def test_archived_budget_and_counterexample():
    assert summarize() == json.loads((ROOT / "summary.json").read_text())
    control = json.loads((ROOT / "controls.json").read_text())
    for panel in control.values():
        assert panel["original"] == [1, 1]
        assert [0, 0] in panel.values()
    panel = control["python-dotenv"]
    assert panel["split_once"][0] == panel["capture_boundary"][0] == 0
    assert panel["split_once"][1] != panel["capture_boundary"][1]


@pytest.mark.skipif(not shutil.which("lean"), reason="Lean is unavailable")
def test_observed_transitions():
    from .check_transitions import replay

    assert replay() == json.loads((ROOT / "transitions.json").read_text())
