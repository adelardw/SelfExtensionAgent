"""Re-run both arms on known targets after the recovery change. No forced encoding."""

import asyncio
import fcntl
import json
import sys
from pathlib import Path
from unittest.mock import patch

from . import patch_probe as probe
from . import report as audit
from . import run as r

ROOT = r.ROOT.with_name("recovery_trial")
ARMS = ("base", "recursive")
original = r.manifest


def manifest():
    m = original()
    for path in (Path(__file__), Path(probe.__file__)):
        m["scripts"]["collective_policy/" + path.name] = r.v.core.fingerprint(
            path.read_text()
        )
    m["criterion"] = (
        "Post hoc retest of known tasks. Base unchanged vs collective with automatic encoding recovery. "
        "No patch forcing or custom controller. All failures count. Single run per cell."
    )
    return m


async def main(args):
    with (
        patch.multiple(r, ROOT=ROOT, ARMS=ARMS, manifest=manifest),
        patch.multiple(audit, ROOT=ROOT, ARMS=ARMS, manifest=manifest),
    ):
        if args == ["report"]:
            with r.study():
                print(json.dumps(audit.report(), sort_keys=True, indent=2))
        elif args == ["live", "--live"]:
            with (ROOT / "live.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                processes = [
                    await asyncio.create_subprocess_exec(
                        sys.executable, "-u", "-m", __spec__.name, str(i), "--live"
                    )
                    for i in range(r.SHARDS)
                ]
                if any(await asyncio.gather(*(p.wait() for p in processes))):
                    raise RuntimeError("incomplete trial")
        else:
            await r.execute(args)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
