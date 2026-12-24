"""Offline checks for paired task accounting. Never run candidate code here."""

import json
import shutil

import pytest

from experiments.swarm_trials.audit import ROOT, campaign, paired, read
from experiments.swarm_trials.run import ARMS, config, outage


def test_protocol_has_no_unbalanced_settings():
    for effort in ("auto", "low"):
        reference = config("solo", effort)
        for arm in ARMS:
            variant = config(arm, effort)
            variant.update(max_delegates=0, swarm_search="off")
            variant["orchestration"]["max_nodes"] = 1
            assert variant == reference


def test_paired_checks_discordance_and_alignment():
    rows = [
        {"case": i, "arm": a, "accepted": a == "adaptive" or i == 0}
        for i in range(7)
        for a in ("solo", "adaptive")
    ]
    result = paired(rows[::-1], "solo")
    assert result["p"] == 2 / 64 and result["ties"] == 1
    assert len(result["wins"]) == 6 and not result["losses"]
    with pytest.raises(AssertionError):
        paired(rows[:-1], "solo")


def test_failed_calls_not_relabelled_as_missing_when_output_too_long():
    assert not outage(
        {"status": "paused", "problems": [["main", "OutputBudgetExceeded", None]]}
    )
    assert outage({"status": "paused", "problems": [["main", "HTTPStatusError", 429]]})
    assert outage({"status": "paused", "problems": [["main", "ReadTimeout", None]]})
    assert outage({"status": "exception", "problems": []})


def test_recompute_published_results():
    summary = read(ROOT / "summary.json")
    for folder, saved in summary.items():
        assert campaign(ROOT / folder) == saved
    assert not summary["auto"]["eligible"] and summary["auto"]["adaptive_vs"] is None
    assert "wine" in summary["dynamic"]["arms"]["adaptive"]["nested_passes"]
    study = summary["evidence"]["arms"]["adaptive"]
    assert study["accepted_replacements"]["portfolio"] == "lean-0"
    assert set(study["nested_passes"]) == {"starlette", "karate", "scaling"}


@pytest.mark.parametrize("damage", ["late", "missing-origin"])
def test_origin_and_verification_must_precede_credit(tmp_path, damage):
    for path in (ROOT / "evidence").glob("*.json"):
        shutil.copyfile(path, tmp_path / path.name)
    target = tmp_path / "portfolio-1-adaptive.json"
    row = read(target)
    events = row["trace"]
    if damage == "late":
        events.insert(0, events.pop())
    else:
        row["trace"] = [e for e in events if e["text"] != "local-proof"]
    target.write_text(json.dumps(row))
    with pytest.raises(AssertionError):
        campaign(tmp_path)


@pytest.mark.parametrize("fault", ["missing", "pressure", "hash", "unverified"])
def test_tampering_is_rejected(tmp_path, fault):
    for path in (ROOT / "control").glob("*.json"):
        shutil.copyfile(path, tmp_path / path.name)
    manifest = tmp_path / "manifest.json"
    target = tmp_path / "click-0-adaptive.json"
    if fault == "missing":
        data = read(manifest)
        data["plan"].pop()
        manifest.write_text(json.dumps(data))
        scores = tmp_path / "scores.json"
        scores.write_text(json.dumps(read(scores)[:-1]))
    elif fault == "pressure":
        data = read(manifest)
        data["settings"]["adaptive"]["orchestration"]["integration_reserve_tokens"] -= 1
        manifest.write_text(json.dumps(data))
    else:
        data = read(target)
        if fault == "hash":
            data["source"] += " "
        else:
            data["trace"].append(
                {"text": "selection", "replaced": True, "selected": "unverified"}
            )
        target.write_text(json.dumps(data))
    with pytest.raises(AssertionError):
        campaign(tmp_path)
