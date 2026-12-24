"""Fork the actual one-slot repair loop at a shared, rejected first write."""

import asyncio
import json
import random
import sys
import tempfile
from collections import Counter
from contextvars import ContextVar
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

from experiments.decision_trial import run as base
from experiments.project_compare.run import ProjectLab
from experiments.swarm_validation.cloud import MODELS
from src.coding.budget import BudgetExceeded
from src.coding.supervisor import Supervisor, _active
from src.coding.swarm_search import SwarmSearch
from src.harness.peer_examples import public_line
from src.harness.repair_ledger import measurement
from .dataset import HERE, COLLECT, check, decode, g, score

ARMS = ("single", "masked", "open")
RUNS = HERE / "runs"
PROMPT = (
    "Deliver a complete, concise Python 3.13 solution using the standard library only. "
    "Only solution.py may change. Check public, repair any failure, then finish immediately. "
    "Generalize beyond the examples. No external actions, I/O, tests in the module or markdown."
)
CALLS = 6
CAP = 0.005
F = base.F
STATE = ContextVar("trial")
EVAL = SwarmSearch.evaluate
EVENT = Supervisor.model_event
metadata = {}
lock = asyncio.Lock()


def config(m, arm):
    cfg = base.config(0, "single" if arm == "single" else "swarm")
    name, provider = MODELS[m]
    cfg.update(
        model=name,
        provider_only=[provider],
        max_wall_seconds=105,
        timeout_seconds=36,
        max_output_tokens=1500,
        max_total_tokens=32000,
        max_cost_usd=CAP,
        max_turns=CALLS + 1,
        provider_retries=0,
        min_request_interval_seconds=0,
        swarm_edge_mask=0 if arm == "masked" else 3,
        swarm_collective="send",
        swarm_sequential_peer=True,
        swarm_evidence_flow=True,
        swarm_chain=True,
        swarm_control=True,
        swarm_case_witness=True,
        swarm_addressed=True,
        swarm_branch_archive=True,
        swarm_hypothesis_game=True,
        swarm_diversity=True,
        swarm_edge_lattice=True,
    )
    cfg["orchestration"].update(
        max_nodes=1 if arm == "single" else 7,
        integration_reserve_tokens=6000,
        integration_reserve_usd=0.0008,
    )
    cfg["orchestration"]["allocation"].update(
        max_model_calls=CALLS, integration_calls=2
    )
    return cfg


def plan(data):
    score.require_integrity()
    blocks = [[k, m] for k in sorted(data) for m in g.MODELS]
    rng = random.Random(713518)
    rng.shuffle(blocks)
    jobs = [[k, m, a] for k, m in blocks for a in rng.sample(ARMS, 3)]
    inputs = [
        HERE / s
        for s in (
            "protocol.md",
            "run.py",
            "dataset.py",
            "public.json",
            "controls.json",
            "audit.py",
        )
    ]
    inputs += [
        HERE.parent / s
        for s in (
            "decision_trial/run.py",
            "swarm_holdout/run.py",
            "swarm_trials/run.py",
            "project_compare/run.py",
            "project_compare/corrected.py",
            "project_compare/evaluate.py",
            "practical/run.py",
            "tool_transfer/run.py",
            "swarm_validation/cloud.py",
            "contrast/score.py",
            "field_trial/run.py",
        )
    ]
    if len(jobs) != 360 or len(jobs) * CAP > 1.81:
        raise ValueError("budget")
    return json.loads(
        json.dumps(
            dict(
                jobs=jobs,
                config={m: {a: config(m, a) for a in ARMS} for m in g.MODELS},
                files={
                    str(f.relative_to(HERE.parent)): g.sha(f.read_bytes())
                    for f in inputs
                },
                runtime=F(base.core.source_hashes()),
                prompt=PROMPT,
            )
        )
    )


def examples(k, d):
    result = {}
    for i, (x, y) in enumerate(decode(d["tests"])):
        call = d["fn"] + "(" + ", ".join(map(repr, x)) + ")"
        if k in COLLECT:
            call = "list(" + call + ")"
        line = (
            f"assert {call} == {y!r}"
            if k != "sqrt"
            else f"assert abs({call} - {y!r}) <= {x[-1]!r}"
        )
        if public_line(line):
            result["c" + str(i)] = line
    return result


def verdict(passed, lines):
    cases = {f"c{i}": v for i, v in enumerate(passed)}
    failures = [lines.get(i, i) for i, v in cases.items() if not v]
    return dict(
        ok=not failures,
        output="passed"
        if not failures
        else "Mismatch or exception: " + "; ".join(failures[:3]),
        case_outcomes=cases,
    )


def goal(k, m, d, lines):
    # First action is recorded in the tool history. Include its body for backends that elide tool data.
    failed = sorted(lines, key=lambda i: (d["passed"][m][int(i[1:])], len(lines[i])))[
        :3
    ]
    return (
        "Repair solution.py. Keep the required function name and signature. "
        "Only check is public. "
        + d["prompt"]
        + "\nInitial rejected implementation:\n"
        + d["seeds"][m]
        + "\nPublic examples:\n"
        + "\n".join(lines[i] for i in failed)
    )


class Lab(ProjectLab):
    project = SimpleNamespace(target="solution.py")

    async def probe(self, source, kind):
        s = STATE.get()
        status, passed = await check(s.k, s.d["fn"], source, s.tests)
        key = F(source)
        s.sources[key] = source
        s.probes.append(
            dict(
                kind=kind,
                actor=s.actor or _active.get(),
                digest=key,
                status=status,
                passed=passed,
            )
        )
        if status != "checked":
            return dict(ok=False, output="Invalid module or check failure: " + status)
        return verdict(passed, s.lines)

    async def preview_candidate(self, name, path, source, *, expected=None):
        if (
            name != "public"
            or path != "solution.py"
            or (expected and self.file_digest(path) != expected)
        ):
            raise ValueError("not a registered preview")
        return await self.probe(source, "preview")

    async def snapshot_check(self, name, network=False):
        t = self.root / "solution.py"
        if network or name != "public" or t.is_symlink() or not t.is_file():
            return dict(ok=False, output="missing module")
        return await self.probe(t.read_text(), "live")


async def evaluate(search, actor, source):
    s = STATE.get()
    ev = search.evidence
    # Register exactly the known failing seed. It still has to execute inside the real loop.
    if (
        actor == "main"
        and source == s.seed
        and ev
        and ev.ledger
        and not ev.ledger.rows
        and not ev.ledger.baseline
    ):
        sample = measurement(verdict(s.d["passed"][s.m], s.lines))
        if not sample or not sample.failed:
            raise ValueError("invalid anchor")
        ev.ledger.baseline["public"] = sample
        s.anchors += 1
    old = s.actor
    s.actor = actor
    try:
        return await EVAL(search, actor, source)
    finally:
        s.actor = old


def capture(self, kind, data):
    if kind == "request":
        msgs = data.get("messages", [])
        edges = []
        for msg in msgs:
            if msg.get("role") != "user":
                continue
            try:
                p = json.loads(msg.get("content", ""))
            except (TypeError, ValueError):
                continue
            issues = p.get("possible_issues") if isinstance(p, dict) else None
            if isinstance(issues, dict):
                for edge in ("peer_evidence", "parent_evidence"):
                    obj = issues.get(edge)
                    if isinstance(obj, dict):
                        edges.append(
                            [
                                edge,
                                obj.get("actor"),
                                g.sha(
                                    json.dumps(
                                        obj, sort_keys=True, ensure_ascii=False
                                    ).encode()
                                ),
                            ]
                        )
        STATE.get().packets.append(
            dict(actor=_active.get(), digest=F(msgs), edges=edges)
        )
    return EVENT(self, kind, data)


class Model(base.Model):
    first = True

    async def prepare(self, client):
        async with lock:
            if self.name not in metadata:
                await super().prepare(client)
                metadata[self.name] = {
                    key: getattr(self, key)
                    for key in (
                        "rates",
                        "reasoning_meta",
                        "supported_parameters",
                        "reasoning_supported",
                        "ready",
                    )
                }
            else:
                self.__dict__.update(metadata[self.name])

    async def _request(self, *a, **kw):
        if (
            STATE.get().dry
            or self.first
            or len(self.admissions) >= CALLS
            or self.failed_requests
        ):
            raise BudgetExceeded("No request admitted")
        return await super()._request(*a, **kw)

    async def __call__(self, messages, schema, effort):
        if self.first:
            self.first = False
            if _active.get() != "main":
                raise RuntimeError("unexpected first actor")
            return schema.model_validate(
                dict(
                    action="tool",
                    tool="write",
                    args=dict(path="solution.py", content=STATE.get().seed),
                )
            )
        return await super().__call__(messages, schema, effort)


async def solve(d, k, m, arm, dry=False):
    key = "-".join((k, m, arm))
    path = RUNS / (key + ".json")
    if not dry and path.exists():
        return
    s = SimpleNamespace(
        k=k,
        d=d,
        m=m,
        seed=d["seeds"][m],
        lines=examples(k, d),
        tests=decode(d["tests"]),
        dry=dry,
        sources={},
        probes=[],
        packets=[],
        actor=None,
        anchors=0,
    )
    STATE.set(s)
    cfg = config(m, arm)
    task = goal(k, m, d, s.lines)
    engine = Model(cfg, asyncio.Semaphore(1))
    with (
        tempfile.TemporaryDirectory() as tmp,
        base.core.run_context.request_scope(key, "trial"),
    ):
        folder = Path(tmp).resolve()
        base.core.hitl.set_work_mode("auto")

        def factory(*args):
            ws = Lab(*args)
            ws.public_case_examples = {"public": s.lines}
            return ws

        agent = base.core.CodingHarness(
            folder,
            model=engine,
            config=cfg,
            workspace_factory=factory,
            system_prompt=PROMPT,
        )
        if not dry:
            path.with_suffix(".started").touch(exist_ok=False)
        start = monotonic()
        result = {}
        error = ""
        try:
            result = await asyncio.wait_for(
                agent.run(task, reasoning="auto", session_id="solve"),
                cfg["max_wall_seconds"] + 3,
            )
        except Exception as exc:
            if dry:
                import traceback

                traceback.print_exc(limit=5)
            error = type(exc).__name__
        elapsed = monotonic() - start
        target = folder / "solution.py"
        final = None
        if (
            target.is_file()
            and not target.is_symlink()
            and target.stat().st_size <= 32000
        ):
            source = target.read_text()
            final = F(source)
            s.sources[final] = source
        usage = engine.usage()
        events = result.get("swarm_search", [])
        row = dict(
            job=[k, m, arm],
            task=F(task),
            seed=F(s.seed),
            final=final,
            sources=s.sources,
            probes=s.probes,
            anchors=s.anchors,
            status=result.get("status", error),
            stop=result.get("completion", {}).get("state", error),
            public="public"
            in getattr(getattr(agent, "workspace", None), "passed", set()),
            seconds=round(elapsed, 4),
            actors=engine.admissions,
            problems=engine.problems,
            peak=engine.parallel,
            packets=s.packets,
            usage={
                n: usage.get(n)
                for n in (
                    "model",
                    "tokens",
                    "tokens_in",
                    "tokens_out",
                    "cost",
                    "calls",
                    "cost_estimated",
                    "cached_tokens",
                    "endpoints_used",
                    "failed_requests",
                    "reasoning_tokens",
                    "truncated_outputs",
                )
            },
            agents=[
                {key: e.get(key) for key in ("id", "parent", "depth", "status", "mode")}
                for e in result.get("agents", [])
            ],
            events=dict(Counter(e["kind"] for e in events)),
            exchanges=[
                {
                    n: e[n]
                    for n in ("actor", "source", "edge", "fact_digest", "fact_bytes")
                    if n in e
                }
                for e in events
                if e["kind"] == "exchange-input"
            ],
        )
        if not dry:
            g.write(path, row)
        else:
            print(
                row["events"],
                row["stop"],
                "anchor",
                s.anchors,
                "preview",
                len(s.probes),
                row["agents"][:3],
            )
        print(
            key,
            row["status"],
            row["public"],
            engine.admissions,
            engine.problems[:1],
            usage["cost"],
            flush=True,
        )
        if (
            usage["cost"] > CAP
            or engine.parallel > 1
            or (engine.provider_error or {}).get("status") in (401, 402, 403)
        ):
            raise RuntimeError("stop: provider or budget")


async def main():
    data = json.loads((HERE / "public.json").read_text())
    mode = sys.argv[1]
    if mode == "dry":
        jobs = [[k, "q9", a] for k in ("gcd", "Mbpp_103") for a in ARMS]
    else:
        p = plan(data)
        if mode == "lock":
            return g.write(HERE / "plan.json", p)
        if mode != "live" or p != json.loads((HERE / "plan.json").read_text()):
            raise ValueError("lock mismatch")
        jobs = p["jobs"][: int(sys.argv[2]) if len(sys.argv) > 2 else None]
        RUNS.mkdir(exist_ok=True)
    gate = asyncio.Semaphore(5)

    async def work(k, m, a):
        async with gate:
            await solve(data[k], k, m, a, mode == "dry")

    with (
        patch.object(SwarmSearch, "evaluate", evaluate),
        patch.object(Supervisor, "model_event", capture),
    ):
        await asyncio.gather(*(work(*args) for args in jobs))


if __name__ == "__main__":
    asyncio.run(main())
