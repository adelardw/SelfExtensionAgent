"""One-time operational reconciliation after the original driver hits its aggregate cap.

Only use after the first process has exited. No originally started job can be retried.
"""

import asyncio
import json
import sys
from unittest.mock import patch

from . import run as live
from .accounting import RESERVE, closed_debit

HERE, RUNS = live.HERE, live.RUNS
RECORD = HERE / "reconciliation.json"


def freeze():
    p = live.load(HERE / "plan.json")
    data = live.inputs()
    if p != json.loads(json.dumps(live.manifest(data))):
        raise ValueError("lock")
    ordered = {"-".join(j): j for j in p["jobs"]}
    files = {path.stem: path for path in RUNS.glob("*.json")}
    started = {path.stem for path in RUNS.glob("*.started")}
    if not files.keys() <= started <= ordered.keys():
        raise ValueError("reservations")
    original = verified = p["seeds"] + (len(started) - len(files)) * RESERVE
    hashes = {}
    for key, path in sorted(files.items()):
        raw = path.read_bytes()
        row = json.loads(raw)
        if row["job"] != ordered[key]:
            raise ValueError("job")
        original += live.book(path, row)
        verified += closed_debit(path, row)
        hashes[key] = live.digest(raw)
    if not verified + RESERVE <= live.TOTAL < original + RESERVE:
        raise ValueError("no local aggregate stop to reconcile")
    lost = {}
    for key in sorted(started - files.keys()):
        k, m, label = ordered[key]
        marker = (RUNS / (key + ".started")).read_bytes()
        if marker:
            raise ValueError("nonempty marker")
        lost[key] = {
            "job": [k, m, label],
            "seed": live.d.F(data[k, m]["seeds"][m]),
            "status": "interrupted",
            "reservation": RESERVE,
            "marker_sha256": live.digest(marker),
        }
    live.d.g.write(
        RECORD,
        {
            "original": original,
            "verified": verified,
            "closed": hashes,
            "interrupted": lost,
            "files": {
                p.name: live.digest(p.read_bytes())
                for p in (
                    HERE / "accounting.py",
                    HERE / "accounting.md",
                    HERE / "resume.py",
                )
            },
        },
    )


def debit(path, row):
    if row["status"] == "interrupted":
        if live.load(RECORD)["interrupted"].get(path.stem) != row:
            raise ValueError("unregistered interruption")
        return RESERVE
    return closed_debit(path, row)


async def finish():
    if not RECORD.exists():
        freeze()
    rec = live.load(RECORD)
    for name, h in rec["files"].items():
        if live.digest((HERE / name).read_bytes()) != h:
            raise ValueError(name)
    for key, h in rec["closed"].items():
        if live.digest((RUNS / (key + ".json")).read_bytes()) != h:
            raise ValueError(key)
    for key, row in rec["interrupted"].items():
        path = RUNS / (key + ".json")
        if not path.exists():
            live.d.g.write(path, row)
        if live.load(path) != row:
            raise ValueError(key)
    print(
        "original debit",
        rec["original"] / 1e9,
        "verified",
        rec["verified"] / 1e9,
        "completed",
        len(rec["closed"]),
        "interrupted",
        len(rec["interrupted"]),
        flush=True,
    )
    with patch.object(live, "book", debit):
        await live.run("live")


if __name__ == "__main__":
    if sys.argv[1:] != ["after-aggregate-stop"]:
        raise ValueError("phase")
    asyncio.run(finish())
