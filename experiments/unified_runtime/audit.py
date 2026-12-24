"""Reproduce pre-integration reports from saved answers. No generation entry point."""

import asyncio
import sys
from unittest.mock import patch

from experiments.collective_runtime.audit import undo
from experiments.compact_policy import queue, quota, run, sensitivity


def historical():
    run.require_integrity()
    previous = undo(run.source_hashes(), "unified_runtime")
    with patch.object(run, "source_hashes", return_value=previous):
        return queue.frozen(), quota.frozen()


def main(which):
    old_queue, old_quota = historical()
    with (
        patch.object(queue, "frozen", return_value=old_queue),
        patch.object(quota, "frozen", return_value=old_quota),
    ):
        if which == "orders":
            return sensitivity.main()
        return asyncio.run({"queue": queue.report, "quota": quota.report}[which]())


if __name__ == "__main__":
    main(sys.argv[1])
