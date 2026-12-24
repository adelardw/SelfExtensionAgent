"""Read-only scoring of frozen A/B/C plans after the scheduler update."""

import asyncio
from pathlib import Path
from unittest.mock import patch

from . import adaptive, audit, checks, measure, retry, run, score


def archived(folder):
    expected = score.read(run.HERE / "results" / "plan.json")
    assert score.read(folder / "plan.json") == expected
    versions = score.read(run.HERE / "branch" / "versions.json")
    path = "src/harness/recursive.py"
    old, new = versions["paths"][path]
    assert run.sha(Path(path).read_bytes()) == new
    assert (
        run.sha((run.HERE / "branch" / "recursive.snapshot").read_bytes())
        == old
        == expected["files"]["recursive.py"]
    )
    for name, digest in expected["files"].items():
        if name == "failure_feedback.py":
            folder_limit = run.HERE / "limit"
            assert run.sha((folder_limit / "feedback.snapshot").read_bytes()) == digest
            paths = score.read(folder_limit / "versions.json")["paths"]
            for filename, (_, current) in paths.items():
                assert run.sha(Path(filename).read_bytes()) == current
            continue
        if name == "recursive.py":
            continue
        source = Path(run.cloud.__file__) if name == "cloud.py" else run.HERE / name
        if not source.exists():
            source = Path("src/harness") / name
        assert run.sha(source.read_bytes()) == digest
    for k, c in run.CASES.items():
        assert expected["versions"][k] == [
            run.sha(c.code(f)[1].encode()) for f in (False, True)
        ]
    result = run.sha((folder / "plan.json").read_bytes())
    assert result == score.read(run.HERE / "results" / "adaptive.json")["base"]
    return result


async def main(root):
    base = adaptive.ROOT
    with (
        patch.object(score, "freeze", archived),
        patch.object(retry, "BASELINE", archived),
    ):
        await audit.audit(base / "a", base / "b", root)
        with patch.object(checks, "DRIVER", adaptive.DRIVER):
            await measure.measure(root, base / "c")


if __name__ == "__main__":
    with checks.runtime() as root:
        asyncio.run(main(root))
