"""Repeat the entire transfer block on the revised runtime, separate receipts."""

import asyncio
import sys

from . import run

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    run.ROOT = run.ROOT.with_name("confirmation")
    asyncio.run(run.main(sys.argv[1:]))
