"""Replay all first drafts. Intervene before the same next scheduled call."""

import asyncio
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from experiments.context_value import trial as tr
from experiments.context_value.projects import CASES
from src.harness.draft_channel import HINT
from src.security.integrity import require_integrity

ROOT = Path(__file__).parent / "runs"
ARMS = ("base", "caller", "peer")
INIT = tr.session
GENERATE = tr.generate
SECOND = replace(
    tr.SECOND,
    instruction=(
        "Write only the specified helper and any required imports. The package imports this helper from inside its public API. "
        "Preserve the exact signature. The public probes are serialized results through the package. "
        "Probe notation does not define the Python types. Derive a general implementation. "
        "Do not call the missing method even indirectly. If present peer_evidence shows a confirmed failing probe and reference result."
        + HINT
    ),
)


def setup(root, project, case, model, cfg, budget):
    s = INIT(root, project, case, model, cfg, budget)
    examples = [{"args": x, "expected": case.reference(*x)} for x in case.public]
    s.task = (
        f"Create {project.target} for {project.reference}. Use only standard library and {case.package}. "
        + case.contract
        + f"\nRequired helper signature:\ndef {case.signature}:\n"
        + "Public adapter examples (data only): "
        + json.dumps(examples)
    )
    s.bind_contract(s.task, ["public"])
    return s


async def generate(s, job):
    await s.library("")
    s.record(
        "experiment-read",
        caller=bool(getattr(s, "callers", None)),
        api_bytes=len(s.api.encode()),
    )
    return await GENERATE(s, job)


def read(path):
    return json.loads(path.read_text())


def manifest():
    plan = tr.manifest()
    plan["scripts"]["study.py"] = tr.run.fingerprint(Path(__file__).read_text())
    plan["criterion"] = (
        "Same failed first drafts, fresh second draw. Base: regular library search. Caller: static caller context. Peer: caller plus verified message. All use identical adapter separation. Reuse caller result for peer only if no message was eligible. No pooling with first study."
    )
    rng = random.Random(1729)
    hashes = {}
    for job in plan["jobs"]:
        k, m, r, _ = job
        stem = f"{k}-{m}-{r}"
        p = tr.OUT / (stem + "-prefix.json")
        hashes[stem] = tr.run.fingerprint(p.read_text())
        assert not read(p)["checked"]
        arms = ["base", "caller"]
        if read(tr.OUT / (stem + ".json"))["offered"]:
            arms.append("peer")
        rng.shuffle(arms)
        job[-1] = arms
    plan["prefixes"] = hashes
    return plan


async def block(k, m, r, arms, smoke=False):
    key = f"{k}-{m}-{r}"
    t = CASES[k]
    prefix = read(tr.OUT / (key + "-prefix.json"))
    outcomes = {}
    original = tr.config
    with (
        patch.multiple(
            tr.run, TASKS={t.package: t.task()}, reference=lambda _: t.reference
        ),
        patch.multiple(tr, session=setup, SECOND=SECOND, generate=generate),
    ):
        for arm in arms:
            path = ROOT / f"{key}-{arm}.json"
            events = []

            def configure(model, mode, a=arm):
                return dict(original(model, mode), swarm_caller_context=a != "base")

            async def wrapped(s, job, ev=events):
                result = await generate(s, job)
                ev.extend(e for e in s.trace if e["kind"] == "experiment-read")
                return result

            with patch.multiple(tr, config=configure, generate=wrapped):
                if not path.exists():
                    row = await tr.attempt(
                        t,
                        tr.MODELS[m],
                        "answer" if arm == "peer" else "silent",
                        prefix["code"],
                        smoke=smoke,
                    )
                    assert len(events) == 1 and events[0]["caller"] == (
                        arm != "base"
                    ), (k, events)
                    if smoke:
                        print(k, arm, events, flush=True)
                        continue
                    row["search"] = events[0]
                    tr.save(path, row)
                row = read(path)
            assert row["offered"] == ("peer" in arms) and row["sent"] == (
                arm == "peer"
            ), (k, arm, row["trace"])
            counts = {
                field: row[field] + prefix[field]
                for field in ("tokens", "calls", "cost", "seconds")
            }
            within = (
                counts["tokens"] <= 24000
                and counts["calls"] <= 2
                and counts["cost"] <= 0.005
                and counts["seconds"] <= 100
            )
            outcomes[arm] = dict(
                counts,
                within=within,
                success=within and row["public"] and row["hidden"] and row["checked"],
                hidden=row["hidden"],
                checked=row["checked"],
            )
    if not smoke:
        outcomes.setdefault("peer", outcomes["caller"])
        path = ROOT / (key + ".json")
        if not path.exists():
            tr.save(path, {"key": key, "outcomes": outcomes, "offered": "peer" in arms})
        print(key, [int(outcomes[a]["success"]) for a in ARMS], flush=True)


def worker(job):
    tr.hitl.set_work_mode("auto")
    asyncio.run(block(*job))


def main(action):
    require_integrity()
    tr.hitl.set_work_mode("auto")
    ROOT.mkdir(exist_ok=True)
    spec = manifest()
    if action == "smoke":
        for k in CASES:
            asyncio.run(block(k, 0, 0, ["base", "caller"], True))
    if action == "freeze":
        tr.save(ROOT / "manifest.json", spec)
    if action == "live":
        assert read(ROOT / "manifest.json") == json.loads(json.dumps(spec))
        start = time.monotonic()
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(worker, spec["jobs"]))
        print(round(time.monotonic() - start))


if __name__ == "__main__":
    main(sys.argv[1])
