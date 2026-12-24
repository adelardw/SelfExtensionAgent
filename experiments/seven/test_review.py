import asyncio
import json

import pytest

from experiments.seven.limits import changes_ok
from experiments.seven.mechanics import run
from experiments.seven.report import ROOT, summarize
from experiments.seven.spans import Module
from src.harness.compact_edit import Changes


def test_reproduce_current_mechanisms():
    assert asyncio.run(run()) == json.loads((ROOT / "candidate.json").read_text())


def test_paired_results():
    assert summarize() == json.loads((ROOT / "report.json").read_text())


def test_limit_edits():
    path = "pkg/file.py"
    assert changes_ok("edit", {"changes": [{"path": path}, {"path": path}]}, path)
    assert not changes_ok(
        "edit", {"changes": [{"path": path}, {"path": "tests/test.py"}]}, path
    )
    assert not changes_ok("edit", {"changes": {}}, path)
    assert not changes_ok("write", {"path": "other.py"}, path)


def test_validate_module():
    region = Module("pkg/file.py", "a=1\nb=2")

    def apply(line):
        return Changes.model_validate(
            {"edits": [{"start": 2, "end": 2, "lines": [line]}]}
        ).apply(region)

    assert apply("b=3") == {"path": region.path, "old": region.old, "new": "a=1\nb=3"}
    with pytest.raises(ValueError):
        apply("b=")


def test_recheck():
    from experiments.seven.recheck import summarize as recheck

    assert recheck() == json.loads((ROOT / "recheck" / "summary.json").read_text())


def test_archive_reconstructs_only_an_exact_successor():
    from experiments.collective_runtime.audit import run as historical
    from experiments.collective_runtime.audit import undo

    versions = json.loads((ROOT / "versions.json").read_text())
    hashes = historical.core.source_hashes()
    current = undo(hashes, "seven")
    assert historical.core.fingerprint(current) == versions["before"]
    hashes["src/coding/harness.py"] = "unexpected"
    assert undo(hashes, "seven") == hashes
