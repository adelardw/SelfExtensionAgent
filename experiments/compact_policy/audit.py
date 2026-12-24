"""Regrade saved first-round drafts against the original assignment without inference."""

import asyncio
import json
from unittest.mock import patch

from experiments.collective_runtime.audit import undo

from . import run, score


async def report():
    run.require_integrity()
    previous = undo(run.source_hashes(), "compact_policy/concise")
    # Only the historical manifest uses the prior inventory. Actual integrity
    # enforcement and independent grading run unchanged on the current system.
    with patch.object(run, "source_hashes", return_value=previous):
        spec = run.frozen()
    print(json.dumps(await score.score(spec), indent=2))


if __name__ == "__main__":
    asyncio.run(report())
