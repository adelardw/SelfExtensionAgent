"""Cross-check physical accounting, replay semantics and audit boundaries."""

import itertools
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from experiments.contrast import queue_cost, regrade, submission
from experiments.contrast_contract.report import report as contract
from experiments.contrast_feedback.report import report as feedback
from experiments.contrast_line import report as line
from experiments.contrast_return.report import report as recovery

ROOT = Path(__file__).resolve().parents[1] / "experiments"


def test_majority_stop_and_invalid_responses():
    for a, b, c in itertools.product((None, "x", "y", "z"), repeat=3):
        prefix = [a, b] if a and a == b else [a, b, c]
        assert line.choose(prefix) == line.choose([a, b, c])
    assert line.choose([None, None, "x"]) == "x"
    assert line.choose(["y", "x", "z"]) == "y"


def test_queue_reserves_before_revealing_the_next_cost():
    reserve = queue_cost.RESERVE
    panel = [(2, True), (reserve, False), (1, True)]
    for order in itertools.permutations(range(3)):
        for limit in [0, reserve - 1, reserve, reserve + 1, 2 * reserve, 3 * reserve]:
            hits, debit, n = queue_cost.prefix(panel, order, limit)
            assert debit == sum(panel[j][0] for j in order[:n]) <= limit
            assert hits == sum(panel[j][1] for j in order[:n])
            assert n == 3 or debit + reserve > limit
            assert all(
                sum(panel[j][0] for j in order[:i]) + reserve <= limit for i in range(n)
            )


def test_new_panels_and_physical_costs():
    results = {}
    for study, compute in [
        ("line", line.report),
        ("feedback", feedback),
        ("return", recovery),
        ("contract", contract),
    ]:
        results[study] = compute()
        assert results[study] == regrade.read(study, "results")
    lines = results["line"]["all"]
    assert lines["B"]["hit"] == lines["C"]["hit"]
    assert lines["B"]["calls"] - lines["C"]["calls"] == 44
    # C reuses B's trace. The feedback study reuses each seed across four policies.
    physical = [(lines[a]["calls"], lines[a]) for a in "ABD"]
    for study in ("feedback", "return"):
        stats = results[study]["physical"]
        physical.append((stats["attempts"], stats))
    arms = results["contract"]["totals"]["all"]
    physical.extend((stats["n"], stats) for stats in arms.values())
    assert sum(n for n, _ in physical) == 1748
    assert sum(s["tokens"] for _, s in physical) == 1613613
    assert sum(s["usd_e9"] for _, s in physical) == 86027139
    assert arms["B"]["public"] > arms["A"]["public"]
    assert arms["B"]["strict"] == arms["A"]["strict"] == 43
    assert regrade.verify() == json.loads((ROOT / "contrast/sources.json").read_bytes())


def test_unpaired_and_misassigned_observations_are_rejected():
    plan = regrade.read("line", "plan")
    records = regrade.read("line", "receipts")
    with pytest.raises(ValueError, match="coverage"):
        line.analyze(plan, records[:-1])
    records[0]["job"] = records[1]["job"]
    with pytest.raises(ValueError, match="job"):
        line.analyze(plan, records)


def test_modified_program_fails_before_execution(monkeypatch):
    original = regrade.read

    def changed(name, file):
        data = original(name, file)
        if file == "sources":
            data[next(iter(data))] += " "
        return data

    monkeypatch.setattr(regrade, "read", changed)
    with pytest.raises(ValueError, match="changed code"):
        regrade.verify()


def test_editorial_package(tmp_path):
    archive = tmp_path / "paper.zip"
    submission.bundle(archive)
    with ZipFile(archive) as z:
        assert set(z.namelist()) == set(submission.FILES)
        assert z.read("paper.pdf").startswith(b"%PDF")
        for tex in ("transfer.tex", "fork-figure.tex"):
            assert f"\\input{{{tex}}}" in z.read("paper.tex").decode()
    with pytest.raises(FileExistsError):
        submission.bundle(archive)
