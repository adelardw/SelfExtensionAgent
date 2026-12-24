"""Public-pass replay. Reuse the frozen task set, admission rules, provider and grader."""

import asyncio
from pathlib import Path
from unittest.mock import patch

from experiments.crosscheck import retry
from experiments.crosscheck.audit import core, demand, read

from .archive import before

ROOT = Path(__file__).parent.resolve()
BASE = retry.ROOT
old_protocol = retry.protocol


def protocol(items):
    actual = core.source_hashes()
    saved = before(actual)
    previous = read(BASE / "manifest.json")
    demand(core.fingerprint(saved) == previous["sources"], "unexpected baseline")
    # Prove the old protocol reproduces the archived manifest. Restore live
    # source inventory before inference, verification or grading can run.
    with patch.object(core, "source_hashes", return_value=saved):
        historical = old_protocol(items)
    demand(
        core.fingerprint(historical) == core.fingerprint(previous), "different protocol"
    )
    return {
        **historical,
        "sources": core.fingerprint(actual),
        "baseline": core.fingerprint(previous),
        "runner": retry.digest(Path(__file__).read_text()),
    }


async def main():
    with patch.object(retry, "ROOT", ROOT), patch.object(retry, "protocol", protocol):
        await retry.main()


if __name__ == "__main__":
    asyncio.run(main())
