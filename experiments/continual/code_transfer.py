"""Fresh Python tests of the exact transport selection policy from the arithmetic holdout."""

import asyncio
import builtins
import fcntl
import random
import sys
from pathlib import Path
from unittest.mock import patch

from . import holdout as h
from . import stream as s

ROOT = Path(__file__).parent.resolve() / "code"
N = 60


def pool():
    rows = s.data.load("mbpp")
    banned = set(
        sorted(
            range(len(rows)),
            key=lambda i: s.hashlib.sha256(f"cross-v1:mbpp:{i}".encode()).digest(),
        )[:24]
    )
    banned.update(s.choose("mbpp", rows))
    excluded = {r["task_id"] for r in s.select().values()} | {
        r["task_id"] for _, _, r in s.ranked("MbppPlus")
    }
    seen = {t["prompt"] for _, t in s.tasks() + h.tasks()}
    order = list(range(len(rows)))
    random.Random("transfer-MBPP-v1").shuffle(order)
    for i in order:
        row = rows[i]
        if (
            i in banned
            or str(row["task_id"]) in excluded
            or f"Mbpp/{row['task_id']}" in excluded
        ):
            continue
        try:
            t = s.data.public("mbpp", row)
            compile(t["tests"], "t", "exec")
        except (StopIteration, ValueError, SyntaxError):
            continue
        if (
            t["prompt"] in seen
            or not t["tests"]
            or not t["entry"].isidentifier()
            or hasattr(builtins, t["entry"])
            or len(t["prompt"].encode()) > 1400
        ):
            continue
        seen.add(t["prompt"])
        yield (f"mbpp-{i}", t), row["code"]


def run(args):
    s.require(args in (["prepare"], ["live", "--live"], ["score"], ["report"]), "stage")
    if args == ["prepare"]:
        ROOT.mkdir(exist_ok=True)
        keys = []
        for item, source in pool():
            if s.grade(item, {"source": source, "status": "valid"}):
                keys.append(item[0])
            if len(keys) == N:
                break
        s.require(len(keys) == N, "reference")
        s.freeze(ROOT / "keys.json", keys)
    keys = s.read(ROOT / "keys.json")
    tasks = {k: t for (k, t), _ in pool()}
    seq = [(k, tasks[k]) for k in keys]
    s.require(len(set(keys)) == len(keys) == N, "sample")
    original = s.manifest

    def manifest(items):
        return {
            **original(items),
            "transfer_script": s.fingerprint(Path(__file__).read_text()),
            "dataset": "MBPP",
        }

    with (
        patch.multiple(h, ROOT=ROOT, N=N, tasks=lambda: seq),
        patch.multiple(
            s, ROOT=ROOT, CFG=dict(s.CFG, structured_output="auto"), manifest=manifest
        ),
    ):
        if args[0] == "live":
            s.require(s.inspect()["status"] == "verified", "integrity")
            with (ROOT / "live.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                asyncio.run(h.run("live"))
        else:
            asyncio.run(h.run(args[0]))


if __name__ == "__main__":
    run(sys.argv[1:])
