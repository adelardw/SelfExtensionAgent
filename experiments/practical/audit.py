"""Regrade the four prior rounds against archived inventories without live inference."""

import asyncio
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from . import confirm, final, rescore, run, transfer


def archived(hashes, revision, files):
    result = hashes.copy()
    for path in files:
        snapshot = run.ROOT / revision / (Path(path).stem + ".snapshot")
        result[path] = sha256(snapshot.read_bytes()).hexdigest()
    return result


async def audit():
    if (
        not __debug__
        or run.inspect()["status"] != "verified"
        or any(run.version(k) != v for k, v in run.base.VERSIONS.items())
    ):
        raise RuntimeError("integrity or dependencies")
    common = ("src/harness/contracts.py", "src/harness/obligations.py")
    fourth = archived(run.source_hashes(), "v4", ("src/coding/harness.py",))
    third = archived(
        fourth,
        "v3",
        ("src/coding/swarm_search.py", "src/harness/contracts.py"),
    )
    third.pop("src/harness/partitions.py")
    second = archived(third, "v2", (*common, "src/coding/harness.py"))
    first = archived(second, "v1", (*common, "src/coding/swarm_search.py"))
    with run.fixtures():
        original = run.json.loads((run.ROOT / "manifest.json").read_bytes())
        assert original["sources"] == run.fingerprint(first)
        assert original["tasks"] == {k: run.base.contract(k) for k in run.CASES}
        assert original["config"] == {a: run.settings(a) for a in run.ARMS}
        assert original["script"] == run.fingerprint(
            [Path(run.__file__).read_text(), (run.ROOT / "projects.py").read_text()]
        )
        assert original["prompt"] == run.PROMPT
        repeat = original | {
            "sources": run.fingerprint(second),
            "repetition": run.fingerprint(
                [Path(confirm.__file__).read_text(), Path(rescore.__file__).read_text()]
            ),
            "order": {k: v[::-1] for k, v in original["order"].items()},
        }
        assert run.json.loads((confirm.ROOT / "manifest.json").read_bytes()) == repeat
        for folder in (run.ROOT, confirm.ROOT):
            with patch.object(run, "ROOT", folder):
                await rescore.rescore()

    # Only the historical manifests see archived source hashes.
    # This entry point accepts no live command or inference option.
    with (
        patch.object(run, "source_hashes", lambda: third),
        patch("sys.argv", ["transfer", "score"]),
    ):
        await transfer.main()
    with (
        patch.object(run, "source_hashes", lambda: fourth),
        patch("sys.argv", ["final", "score"]),
    ):
        await final.main()


if __name__ == "__main__":
    asyncio.run(audit())
