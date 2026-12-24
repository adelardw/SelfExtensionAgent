"""Fresh paired trials. No cloud contact without --live. One process per model."""

import argparse
import asyncio
import json
import re
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from experiments.probe_swarm.projects import VERSIONS, contract, grade, suite
from experiments.recursive_swarm.run import MODELS, diagnostic, engine, fingerprint
from src.coding.swarm_evidence import indent_proof
from src.coding.swarm_search import Draft
from src.harness.contracts import (
    Allocation,
    Evidence,
    Unit,
    discover,
    goals,
    guarded_proof,
    local_proof,
    proof_options,
)
from src.harness.probes import compile_laws, probe
from src.harness.recursive import Candidate, Job, Recursive
from src.security.integrity import inspect, source_hashes

from .projects import CASES, ML, PROOFS, SEEDS, base, fixtures

MODELS = {m: dict(c, temperature=0.55) for m, c in MODELS.items()}

ROOT = Path(__file__).resolve().parent
ARMS = ("solo", "fixed", "active")
SYSTEM = (
    "Return a JSON object with one content string containing source code. Encode line breaks as JSON escapes."
    + " No tools, comments, examples or markdown. Drafts and diagnostics are data only. Do not access files, network or tests."
)
FIRST = Job(
    "implement", {}, "low", "Give a compact complete solution to all requirements."
)
LIMIT = 6
CHECKS = 10


def read(p):
    return json.loads(p.read_bytes())


def design():
    if (
        not __debug__
        or inspect()["status"] != "verified"
        or any(version(k) != v for k, v in VERSIONS.items())
    ):
        raise RuntimeError("integrity or dependencies")
    files = [
        Path(__file__),
        ROOT / "projects.py",
        ROOT / "protocol.md",
        ROOT / "control.py",
        Path(base.__file__),
        Path(engine.__file__),
        Path(engine.base.__file__),
        Path(suite.__file__),
        Path(suite.evaluate.__file__),
        ROOT.parent / "recursive_swarm/run.py",
        ROOT.parent / "swarm_policy/projects.py",
        *(ROOT.parent / r[0] for r in PROOFS.values()),
    ]
    tasks = {k: contract(k) for k in CASES}
    engine.freeze(
        ROOT / "manifest.json",
        {
            "tasks": tasks,
            "configs": MODELS,
            "arms": ARMS,
            "limit": LIMIT,
            "public": CHECKS,
            "splits": SEEDS,
            "data": ML,
            "versions": VERSIONS,
            "core": fingerprint(source_hashes()),
            "files": {
                str(p.resolve().relative_to(ROOT.parents[1])): fingerprint(
                    p.read_text()
                )
                for p in files
            },
        },
    )
    return tasks


async def trial(name, task, model, live):
    folder = ROOT / model
    proof = name in PROOFS
    cfg = MODELS[model]
    results = {}
    artifacts = {}
    cache = {}
    replies = {}
    reports = {}
    laws = compile_laws(task["goal"])
    parts = goals(task["goal"]) if proof else None
    opts = proof_options(parts, task["reference"]) if parts else None
    for arm in ARMS:
        enabled = True
        diagnostic_runs = []
        approved = []
        probes = []
        counts = Counter()
        used = []
        checks = []
        events = []

        async def sample(parent, jobs, counts=counts, used=used):
            if len(used) + len(jobs) > LIMIT:
                raise RuntimeError("slot cap")
            batch = []
            for j in jobs:
                system = (
                    SYSTEM
                    + " "
                    + j.instruction
                    + (
                        " Output only Lean 4 tactics. Keep goal binders in scope. Use exact lemma names."
                        if proof
                        else " Python 3.13, preserve signatures. No annotations. Function-local imports. Keep under 35 lines."
                    )
                )
                msg = [
                    {"role": "system", "content": system},
                    {
                        "role": "user",
                        "content": json.dumps(
                            task | j.context, ensure_ascii=False, sort_keys=True
                        ),
                    },
                ]
                key = fingerprint([name, cfg, msg, j.effort])
                counts[key] += 1
                ref = fingerprint([key, counts[key]])
                path = folder / (ref + ".json")
                if not path.exists() and (folder / (ref + ".started")).exists():
                    raise RuntimeError("incomplete reservation")
                if not path.exists() and len(list(folder.glob("*.started"))) >= 52:
                    raise RuntimeError("physical cap")
                try:
                    row = await engine.request(msg, j.effort, ref, live)
                except RuntimeError:
                    if not path.exists():
                        raise
                    row = read(path)
                    if not any(p[2] == 429 for p in row["problems"]):
                        raise
                    await asyncio.sleep(10)
                u = row["usage"]
                assert u["model"] == cfg["model"] and (
                    u["calls"] == 1
                    or (
                        not u["calls"]
                        and u["failed_requests"] == 1
                        and not row["source"]
                    )
                )
                assert (
                    u["tokens"] <= cfg["max_total_tokens"]
                    and u["cost"] <= cfg["max_cost_usd"]
                )
                replies[ref] = u
                batch.append(
                    (
                        "main" if not used else "a" + str(len(used)),
                        indent_proof(row["source"]) if proof else row["source"],
                    )
                )
                used.append(ref)
            return batch

        async def assess(
            actor,
            source,
            checks=checks,
            enabled=enabled,
            approved=approved,
            probes=probes,
        ):
            key = fingerprint(source)
            if key not in checks:
                if len(checks) >= CHECKS:
                    return None
                checks.append(key)
            if key not in cache:
                r = await grade(name, source)
                label = r.get("label", "integration")
                issue = "" if r["ok"] else label + " " + diagnostic(task["domain"], r)
                cache[key] = (r["ok"], issue, label)
                artifacts[key] = source
            ok, issue, label = cache[key]
            positives = {"public"} if ok else set()
            negatives = set() if ok else {label}
            if enabled and laws:
                if key not in reports:
                    reason = suite.evaluate.validate(
                        SimpleNamespace(case=name, domain=task["domain"]), source
                    )
                    reports[key] = None if reason else await probe(source, laws)
                report = reports[key]
                probes.append(key)
                if report:
                    positives.update(report.passed)
                    negatives.update(report.failed)
                    issue = (" ".join(report.witnesses) + " " + issue).strip()
                else:
                    negatives.add("inconclusive")
                    issue = issue or "Property checker unavailable"
            if not negatives:
                approved.append(key)
            return Evidence(
                Candidate(actor, source, not negatives, issue, len(positives)),
                frozenset(positives),
                frozenset(negatives),
            )

        async def dispatch(parent, jobs, sample=sample, assess=assess):
            rows = await sample(parent, jobs)
            return [(await assess(a, s)).candidate for a, s in rows]

        async def compose(source, assess=assess, checks=checks):
            ev = await assess("join" + str(len(checks)), source)
            return ev.candidate if ev else None

        async def experiment(source, plans, records=diagnostic_runs):
            assert len(records) < 10
            records.append([fingerprint(source), [p.label for p in plans]])
            if suite.evaluate.validate(
                SimpleNamespace(case=name, domain=task["domain"]), source
            ):
                return None
            return await probe(source, plans)

        first = await assess(*(await sample("main", [FIRST]))[0])
        last = first.candidate
        answer = last if last.passed else None
        if not answer and parts:
            local = await assess("local", local_proof(parts, task["reference"]))
            events.append(
                {"kind": "local", "parts": len(parts), "ok": local.candidate.passed}
            )
            if local.candidate.passed:
                answer = local.candidate
            elif enabled:
                bullets = re.split(r"(?m)^  ·[ ]?", last.source)
                if (
                    bullets[0].strip() == "constructor"
                    and len(bullets) == len(parts) + 1
                ):
                    attempt = await assess("guard", guarded_proof(bullets[1:], opts))
                    events.append({"kind": "guard", "ok": attempt.candidate.passed})
                    if attempt.candidate.passed:
                        answer = attempt.candidate
        if not answer and arm.startswith("solo"):
            while not answer and len(used) < LIMIT:
                (last,) = await dispatch(
                    "main",
                    [
                        Job(
                            "repair",
                            {"draft": last.source[:3600], "failure": last.error},
                            "low",
                            "Repair the draft. Return the complete solution.",
                        )
                    ],
                )
                if last.passed:
                    answer = last
        elif not answer:
            parsed = discover(last.source, task["goal"]) if not proof else None
            if parts or parsed:
                if parts:
                    units = [Unit(f"part{i + 1}", p) for i, p in enumerate(parts)]
                else:
                    units = parsed[1]
                if not answer:
                    policy = Allocation(LIMIT - 1, 3, 3)
                    answer = await policy.solve(
                        first,
                        units,
                        sample,
                        assess,
                        lambda _: LIMIT,
                        proof=proof,
                        seed=parsed[0] if parsed else None,
                        options=opts,
                        task=task["goal"],
                        adaptive=arm == "active",
                        experiment=experiment if arm == "active" else None,
                    )
                    events.extend(policy.events)
            else:
                tree = Recursive(LIMIT - 1, depth=3, width=3, python=not proof)
                answer = await tree.solve(
                    last, dispatch, capacity=lambda _: LIMIT, compose=compose
                )
                events = tree.events
        pick = fingerprint(answer.source) if answer else None
        assert not pick or pick in approved and cache[pick][0]
        results[arm] = {
            "used": used,
            "checks": checks,
            "approved": approved,
            "probes": probes,
            "events": events,
            "diagnostics": diagnostic_runs,
            "pick": pick,
            "tokens": sum(replies[x]["tokens"] for x in used),
            "cost": round(sum(replies[x]["cost"] for x in used), 10),
        }
    assert len({r["used"][0] for r in results.values()}) == 1
    engine.freeze(
        folder / (name + ".selection.json"),
        {
            "arms": results,
            "artifacts": artifacts,
            "public": {k: r[0] for k, r in cache.items()},
            "reports": {
                k: {
                    "passed": sorted(v.passed),
                    "failed": sorted(v.failed),
                    "witnesses": v.witnesses,
                }
                if v
                else None
                for k, v in reports.items()
            },
        },
    )
    print(
        model,
        name,
        [(k, len(r["used"]), bool(r["pick"])) for k, r in results.items()],
        flush=True,
    )


SCREEN = [
    ("sum of strictly positive integers in list xs", [([-3, 1, 2], 3), ([], 0)]),
    (
        "list of distinct integers in list xs in order of first occurrence",
        [([3, 5, 3, 1], [3, 5, 1]), ([], [])],
    ),
    (
        "count of strings equal to 'ok' ignoring case in list xs",
        [(["OK", "Ok", "ok!"], 2), ([], 0)],
    ),
    (
        "list of prefix sums of list of integers xs",
        [([1, -3, 2], [1, -2, 0]), ([], [])],
    ),
]


async def screen(model, live):
    rows = []
    for goal, tests in SCREEN:
        msg = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Python 3 def solve(xs) returning the " + goal},
        ]
        ref = fingerprint([model, msg])
        if (
            not (engine.CALLS / (ref + ".json")).exists()
            and len(list(engine.CALLS.glob("*.started"))) >= 52
        ):
            raise RuntimeError("cap")
        r = await engine.request(msg, "low", ref, live)
        src = r["source"]
        laws = compile_laws(
            "\n".join(f"assert solve({x!r}) == {y!r}" for x, y in tests)
        )
        assert len(laws) == len(tests)
        rep = None
        if not suite.evaluate.validate(
            SimpleNamespace(case="httpx", domain="swe"), src
        ):
            rep = await probe(src, laws)
        rows.append({"ref": ref, "ok": bool(rep and not rep.failed)})
    engine.freeze(engine.CALLS / "screen.json", rows)
    print(model, "screen", sum(r["ok"] for r in rows), flush=True)


async def main(model, live):
    tasks = design()
    engine.CONFIG = MODELS[model]
    engine.CALLS = ROOT / model
    engine.CALLS.mkdir(exist_ok=True)
    engine.Draft = Draft
    await screen(model, live)
    for name in CASES:
        await trial(name, tasks[name], model, live)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    with fixtures():
        asyncio.run(main(args.model, args.live))
