"""Mechanism replication with an admission check for actual model deliveries."""

import asyncio
import sys
from unittest.mock import patch

from . import fork
from .run import HERE

if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] != ["--live"]:
        raise SystemExit("use --live")
    with patch.object(fork, "HERE", HERE / "receipts"):
        asyncio.run(fork.main(True))
