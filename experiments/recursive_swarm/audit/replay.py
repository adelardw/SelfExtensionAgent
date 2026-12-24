"""Offline-only replay. Validate historical inputs without changing the live integrity check."""

import asyncio
import hashlib
from collections import Counter
from unittest.mock import patch

from .. import run as base
from ..grounded import run as grounded
from .resume import resume
from .score import ROOT, read, score

ARCHIVE = ROOT / "audit"
LIVE = "f5a0ef7a39e4d74fc89ae0936425bf2a0de46464c27b3f41800ffbb82852620f"


def archived_design():
    manifest = read(ROOT / "manifest.json")
    from experiments.collective.audit.previous import previous as before_collective

    hashes = before_collective(base.source_hashes())
    hashes.pop("src/harness/inquiry.py", None)
    hashes.pop("src/harness/probes.py", None)
    original = read(ARCHIVE / "core.json")
    if "src/harness/contracts.py" in hashes:
        # Only the later contract adapter touched these files. The historical
        # sampler calls Recursive directly and never loads that adapter.
        hashes.pop("src/harness/contracts.py")
        hashes["src/coding/swarm_search.py"] = hashlib.sha256(
            (ROOT.parent / "contract_swarm/before.snapshot").read_bytes()
        ).hexdigest()
    if base.inspect()["status"] != "verified" or base.fingerprint(hashes) != LIVE:
        raise RuntimeError("live source changed")
    hashes.pop("src/harness/lemma_search.py")
    hashes["src/coding/swarm_search.py"] = hashlib.sha256(
        (ARCHIVE / "swarm_search.snapshot").read_bytes()
    ).hexdigest()
    if (
        any(hashes[k] != v for k, v in original.items())
        or base.fingerprint(hashes) != manifest["source"]
    ):
        raise RuntimeError("archive mismatch")
    for path, digest in manifest["files"].items():
        if base.fingerprint((ROOT.parents[1] / path).read_text()) != digest:
            raise RuntimeError(path)
    if any(base.version(k) != v for k, v in manifest["versions"].items()):
        raise RuntimeError("version mismatch")
    tasks = {case: base.contract(case) for case in base.CASES}
    base.engine.freeze(
        ROOT / "manifest.json",
        {
            **manifest,
            "tasks": tasks,
            "models": base.MODELS,
            "limit": base.LIMIT,
            "arms": base.ARMS,
            "datasets": base.ML,
            "splits": base.SEEDS,
        },
    )
    return tasks


def ledger():
    totals = {}
    for series, root in (("primary", ROOT), ("followup", grounded.ROOT)):
        counts = Counter()
        for model in base.MODELS:
            first = {
                read(ROOT / model / (case + ".selection.json"))["arms"]["solo"]["used"][
                    0
                ]
                for case in base.CASES
            }
            files = {f.stem: f for f in (root / model).glob("?" * 64 + ".json")}
            starts = {f.stem for f in (root / model).glob("*.started")}
            copied = first if series == "followup" else set()
            assert starts == set(files) - copied and copied <= set(files)
            for ref, path in sorted(files.items()):
                if ref in copied:
                    assert path.read_bytes() == (ROOT / model / path.name).read_bytes()
                    counts["copies"] += 1
                    continue
                row = read(path)
                counts["attempts"] += 1
                for field in ("tokens", "cost", "calls", "failed_requests"):
                    counts[field] += row["usage"][field]
                if row["error"]:
                    counts[row["error"]] += 1
        counts["cost"] = round(counts["cost"], 10)
        totals[series] = dict(counts)
    print(totals, flush=True)
    base.engine.freeze(ARCHIVE / "costs.json", totals)


async def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    with base.fixtures():
        archived_design()
    ledger()
    # The benchmark only uses Recursive, not the later CLI-only Lean adapter.
    # Replace the experiment manifest builder only. Never change verifier or permissions.
    with patch.object(base, "design", archived_design):
        for model in base.MODELS:
            await resume(model, False)
            await grounded.run(model, False)
    with base.fixtures():
        await score(ROOT)
        await score(grounded.ROOT)


if __name__ == "__main__":
    asyncio.run(main())
