"""Receipt and counterfactual checks. Keep interventions separate from natural trials."""

import argparse
import asyncio
import json
from collections import Counter
from unittest.mock import patch

from src.runtime import hitl

from .run import CASES, HERE, base, manifest


def read(path):
    return json.loads(path.read_bytes())


def demand(ok, job):
    if not ok:
        raise ValueError(f"Evidence mismatch at {job}")


def history():
    rows = []
    for cohort in ("trial", "repeat", "transfer"):
        folder = HERE.parent / "control" / cohort
        for score in read(folder / "scores.json"):
            d = read(folder / ("-".join(map(str, score["job"])) + ".json"))
            demand(base.fingerprint(d) == score["receipt"], score["job"])
            rows.append(d)
    events = [e for d in rows for e in d["events"]]
    markets = [e for e in events if e["kind"] == "recursive-peer-market"]
    return {
        "runs": len(rows),
        "markets": len(markets),
        "offers": sum(e["offers"] for e in markets),
        "pairs": sum(
            e["kind"] == "recursive-group" and len(e["roles"]) == 2 for e in events
        ),
        "received": Counter(e["edge"] for e in events if e["kind"] == "exchange-input"),
    }


async def cohort(check):
    root = base.ROOT
    spec = read(root / "manifest.json")
    from experiments.collective_runtime.audit import undo

    original = base.fingerprint(
        undo(base.source_hashes(), "discovery")
        if root.name in {"final", "repeat"}
        else undo(base.source_hashes(), "chain/reserve")
        if root.name == "transfer"
        else undo(base.source_hashes(), "chain/retry")
    )
    expected = {**base.manifest(), "version": original}
    demand(spec == json.loads(json.dumps(expected)), root.name)
    scores = read(root / "scores.json")
    arms = {arm: Counter() for arm in base.ARMS}
    blocks = {}
    for job, cfg, score in zip(base.jobs(), spec["configs"], scores, strict=True):
        task, m, arm = job
        case = base.CASES[task]
        common = base.config(case, base.MODELS[m], "serial")
        demand(
            {
                **common,
                "swarm_chain": arm != "prior",
                "swarm_sequential_peer": arm == "chain",
            }
            == cfg,
            job,
        )
        path = base.path(job)
        d = read(path)
        demand(
            path.with_suffix(".started").exists()
            and d["job"] == score["job"] == list(job)
            and base.fingerprint(d) == score["receipt"],
            job,
        )
        u = d["usage"]
        demand(u["model"] == cfg["model"], job)
        within = (
            0 <= u["tokens"] <= cfg["max_total_tokens"]
            and 0 <= u["cost"] <= cfg["max_cost_usd"]
            and d["admitted"] + d["owner"] <= cfg["max_turns"]
            and 0 <= d["seconds"] <= cfg["max_wall_seconds"]
        )
        if check:
            verdict = await base.grade(case, d["answer"])
            demand(verdict["exit_code"] >= 0 and verdict["ok"] == score["hidden"], job)
        done = d["status"] == "done"
        ok = bool(done and score["hidden"] and within and not d["error"])
        demand(score["within"] == within and score["ok"] == ok, job)
        t = arms[arm]
        t.update(
            runs=1,
            solved=int(ok),
            false_done=int(done and not score["hidden"]),
            within=int(within),
            tokens=u["tokens"],
            usd=u["cost"],
            calls=u["calls"],
            errors=len(d["issues"]) + int(bool(d["error"])),
            estimated=int(bool(u["cost_estimated"])),
        )
        for e in d["events"]:
            k = e["kind"]
            if k == "representation-probe" and e.get("law"):
                t["probes"] += 1
                t["contradictions"] += int(e["consistent"] is False)
            if k == "chain-rescue-result":
                t["rescue_passed"] += int(e["passed"])
            if k == "exchange-input":
                t[e["edge"]] += 1
            if k == "context-endpoint" and e["channel"] == "peer_evidence":
                t["delivered_pass"] += int(e["delivered"] and e["passed"])
            if k in {
                "peer-window",
                "peer-saved",
                "chain-recheck",
                "chain-restored",
                "chain-reserved",
                "chain-rescue",
                "chain-rescue-result",
                "law-unavailable",
            }:
                t[k] += 1
        blocks.setdefault(f"{task}-{m}", {})[arm] = ok
    for t in arms.values():
        t["usd"] = round(t["usd"], 9)
    pairs = {}
    for other in base.ARMS[:-1]:
        signs = [int(b["chain"]) - int(b[other]) for b in blocks.values()]
        pairs[other] = {
            "wins": signs.count(1),
            "ties": signs.count(0),
            "losses": signs.count(-1),
        }
    return {"totals": arms, "solved": blocks, "chain_vs": pairs}


async def main(check):
    if check:
        hitl.set_work_mode("auto")
    with (
        patch.object(base, "ROOT", HERE / "trial"),
        patch.object(base, "CASES", CASES),
        patch.object(base, "ARMS", ("prior", "serial", "chain")),
        patch.object(base, "manifest", manifest),
    ):
        trial = await cohort(check)
    from .channel import spec

    with (
        patch.object(base, "ROOT", HERE / "channel"),
        patch.object(base, "CASES", {"raster": CASES["raster"]}),
        patch.object(base, "ARMS", ("serial", "chain")),
        patch.object(base, "manifest", spec),
    ):
        channel = await cohort(check)
    from . import transfer

    with (
        patch.object(base, "ROOT", HERE / "transfer"),
        patch.object(base, "CASES", transfer.CASES),
        patch.object(base, "ARMS", ("prior", "serial", "chain")),
        patch.object(base, "manifest", transfer.spec),
    ):
        middle = await cohort(check)
    from . import final

    with (
        patch.object(base, "ROOT", HERE / "final"),
        patch.object(base, "CASES", final.CASES),
        patch.object(base, "ARMS", ("prior", "serial", "chain")),
        patch.object(base, "manifest", final.spec),
    ):
        frozen = await cohort(check)
    from .repeat import repeat_spec

    with (
        patch.object(base, "ROOT", HERE / "repeat"),
        patch.object(base, "CASES", final.CASES),
        patch.object(base, "ARMS", ("prior", "serial", "chain")),
        patch.object(base, "manifest", repeat_spec),
    ):
        repeat = await cohort(check)
    return {
        "archive": history(),
        "trial": trial,
        "injection": channel,
        "transfer": middle,
        "final": frozen,
        "repeat": repeat,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recheck", action="store_true")
    print(
        json.dumps(
            asyncio.run(main(parser.parse_args().recheck)), indent=2, sort_keys=True
        )
    )
