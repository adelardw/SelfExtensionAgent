"""The context given to a new worker contains statements only."""
import asyncio
import json
import shutil

import pytest

from experiments.swarm_trials import compose
from experiments.swarm_trials.audit import ROOT, campaign, read


def test_isolated_interface(tmp_path):
    p = compose.build(tmp_path)
    api = (tmp_path / p.reference).read_text()
    assert "Portfolio.projectGoal" in api and "Timing.projectGoal" in api
    assert ":= by" not in api
    assert not (tmp_path / p.target).exists()
    assert {f.name for f in tmp_path.iterdir()} == {p.reference, "Goal.lean"}
    assert len(api.encode()) <= 1024
    for folder, case, stage, *_ in compose.FILES:
        assert read(folder / f"{case}-{stage}-adaptive.json")["source"] not in api
    assert not asyncio.run(compose.check("  sorry\n"))["ok"]


@pytest.mark.parametrize("damage", ["body", "accepted", "label"])
def test_modified_dependency_rejected(tmp_path, monkeypatch, damage):
    (folder, *spec), other = compose.FILES
    monkeypatch.setattr(compose, "FILES", ((tmp_path, *spec), other))
    for name in ("portfolio-1-adaptive.json", "scores.json"):
        shutil.copyfile(folder / name, tmp_path / name)
    if damage == "accepted":
        file = tmp_path / "scores.json"
        data = read(file)
        for item in data:
            item["passed"] = False
    else:
        file = tmp_path / "portfolio-1-adaptive.json"
        data = read(file)
        data["source" if damage == "body" else "arm"] = "changed"
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        compose.inputs()


def test_frozen_trials_have_the_same_core():
    campaigns = [ROOT / d for d in ("evidence", "fresh_run")]
    manifests = [read(folder / "manifest.json") for folder in campaigns]
    for key in ("harness", "prompt", "settings", "effort", "dependencies", "data"):
        assert manifests[0][key] == manifests[1][key]
    assert all(campaign(folder)["eligible"] for folder in campaigns)
