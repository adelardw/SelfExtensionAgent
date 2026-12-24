"""Offline diagnostic only. Never substitutes drafts or changes a frozen score."""

import asyncio
import json
from types import SimpleNamespace

from experiments.field_trial.checks import copy_deps
from experiments.field_trial.run import ARMS, MODELS, core
from src.coding.swarm_search import SwarmSearch
from src.harness.probes import compile_laws, probe

from .run import ROOT
from .tasks import CASES


async def main():
    if core.inspect()["status"] != "verified":
        raise RuntimeError("unverified sources")
    records = []
    host = SimpleNamespace(prepare_probe_dependencies=copy_deps)
    search = SwarmSearch(
        SimpleNamespace(
            ws=host, harness=SimpleNamespace(config={"swarm_policy": "recursive"})
        ),
        "adaptive",
    )
    for name, c in CASES.items():
        laws = compile_laws(c.goal())
        if c.domain != "ml" or not laws:
            continue
        for i in range(len(MODELS)):
            for a in ARMS:
                filename = f"{name}-{i}-{a}.json"
                r = json.loads((ROOT / "runs" / filename).read_bytes())
                code = r["answer"]
                bare = await probe(code, laws)
                same = await search.probe_candidate(code, laws)
                records.append(
                    {
                        "path": filename,
                        "public": r["public"],
                        "hash": core.fingerprint(r),
                        "bare": bare is not None,
                        "with_project": same is not None,
                        "laws_pass": bool(same and not same.failed),
                    }
                )
    core.freeze(
        ROOT / "diagnostic_final.json",
        {"sources": core.fingerprint(core.source_hashes()), "rows": records},
    )
    print(
        len(records),
        {k: sum(r[k] for r in records) for k in ("bare", "with_project", "laws_pass")},
    )


if __name__ == "__main__":
    asyncio.run(main())
