"""Per-run arbitration. A discovered obligation is never permission to run a command."""

import ast
import asyncio
import hashlib
import itertools
import json
import re
import time
from pathlib import Path

from .coordination import files
from .swarm_graph import _imports, _path, stages


def inferred_steps(ws, required, task):
    """Only unambiguous Python script -> module ownership. Keep integration checks global."""
    if not 2 <= len(required) <= 16:
        return {}
    targets = {p for p in files(task) if p.endswith(".py")}
    owners = {}
    fixtures = set()

    def imports(path):
        source = ws.path(_path(ws, path))
        if not source.is_file() or source.stat().st_size > 32000:
            raise ValueError("unbounded input")
        tree = ast.parse(source.read_bytes())
        return {p for p in _imports(path, tree) if not p.endswith("/__init__.py")}

    try:
        for name in sorted(required):
            argv = ws.checks[name]
            if not argv:
                continue
            runner = Path(argv[0]).name
            tail = argv[1:]
            if runner in {"python", "python3"} and tail[:2] == ["-m", "pytest"]:
                runner, tail = "pytest", tail[2:]
            if runner == "pytest":
                tail = [a for a in tail if a != "-q"]
            if runner not in {"python", "python3", "pytest"} or len(tail) != 1:
                continue
            test = tail[0]
            if test.startswith("-") or not test.endswith(".py"):
                continue
            fixtures.add(test)
            refs = imports(test)
            if len(refs) > 128:
                return {}
            local = {p for p in refs if p in targets or ws.path(_path(ws, p)).is_file()}
            if len(local) != 1:
                continue
            path = local.pop()
            _path(ws, path)
            if path in owners:
                return {}
            owners[path] = (name, test)
        if len(owners) < 2 or fixtures.intersection(owners):
            return {}
        plan = {}
        for path, (name, test) in owners.items():
            deps = imports(path) & owners.keys() if ws.path(path).is_file() else set()
            plan[name] = {"outputs": [path], "inputs": sorted({test} | deps)}
        return stages(ws, {"swarm_steps": plan}, required)
    except (
        OSError,
        ValueError,
        SyntaxError,
        RecursionError,
        TypeError,
        LookupError,
    ):
        return {}


def examples(task):
    """Literal, single-line Python examples supplied by the operator. Never eval task code."""
    from src.harness.verification import Reference

    paths = {p for p in files(task) if p.endswith(".py")}
    if len(paths) != 1 or len(task) > 16000:
        return {}
    lines = task.splitlines()
    samples = {}
    for command, answer in itertools.pairwise(lines):
        if not command.strip().startswith(">>> ") or len(command) + len(answer) > 512:
            continue
        try:
            call = ast.parse(command.strip()[4:], mode="eval").body
            if (
                not isinstance(call, ast.Call)
                or not isinstance(call.func, ast.Name)
                or call.keywords
                or not call.args
                or call.func.id.startswith("_")
            ):
                continue
            args = [ast.literal_eval(a) for a in call.args]
            expected = ast.literal_eval(answer.strip())
            # The isolated comparator supports numbers, strings, bool, null and lists.
            from src.harness.verification import agrees

            if not agrees(expected, expected, 0):
                continue
            pair = [args, expected]
            if json.loads(json.dumps(pair, allow_nan=False)) != pair:
                continue
            samples.setdefault(call.func.id, []).append((args, expected))
        except (ValueError, SyntaxError, TypeError, RecursionError, OverflowError):
            continue
    if len(samples) == 1:
        name, pairs = next(iter(samples.items()))
        if 3 <= len(pairs) <= 24 and len({json.dumps(x) for x, _ in pairs}) == len(
            pairs
        ):
            return {paths.pop(): Reference(name, tuple(pairs))}
    return {}


class Runtime:
    def __init__(self, owner, ws, task, required, initial, *, resume):
        self.owner, self.ws = owner, ws
        self.required, self.initial = required, initial
        cfg = owner.config
        self.origin = "operator" if cfg.get("swarm_steps") else "none"
        self.events = []
        self.scheduled = set()
        ws.acceptance_snapshots = {}
        self.proofs = {}
        self.blocked = {}
        self.experience = None
        self.refs = {}
        self.source = "none"
        self.bound = set()
        self.enabled = cfg.get("swarm_actions", True)
        self.commands = {n: tuple(ws.checks[n]) for n in required}
        self.controller = None
        if (
            self.enabled
            and cfg.get("swarm_obligation_control", True)
            and cfg.get("swarm_infer_steps", True)
            and "swarm_steps" not in cfg
            and cfg.get("swarm_memory") != "off"
            and self.commands
            and "probe" in getattr(ws, "verifier_tools", ())
        ):
            from .obligation_control import ObligationControl

            control = ObligationControl(self, task)
            if control.candidates:
                self.controller = control
                ws.tracked_suites = set(control.candidates)
                ws.suite_snapshots = {}
        if cfg.get("swarm_verification", True) and "probe" in getattr(
            ws, "verifier_tools", ()
        ):
            supplied = owner.acceptance_references
            if supplied and len(supplied) <= 4:
                self.refs, self.source = dict(supplied), "host"
            elif not supplied and not resume:
                self.refs = examples(task)
                if self.refs:
                    self.source = "task"
        if (
            "swarm_steps" not in cfg
            and cfg.get("swarm_memory") != "off"
            and cfg.get("swarm_infer_steps", True)
        ):
            plan = inferred_steps(ws, required, task)
            if plan:
                from .workflows import continual_defaults, stage_policy

                cfg["swarm_steps"] = plan
                stage_policy(cfg)
                if cfg.get("swarm_continual"):
                    continual_defaults(cfg)
                self.origin = "imports"
        self.modules = {}
        self.outputs = set()
        self.attempted = set()
        if (
            self.origin == "imports"
            and self.enabled
            and not resume
            and cfg.get("swarm_module_drafts", False)
        ):
            self.modules = self.module_targets(task, cfg["swarm_steps"])
            self.outputs = {p for p, _ in self.modules.values()}

    def module_targets(self, task, steps):
        """One function per explicitly requested new module. Never generate a path from test text."""
        if (
            len(task.encode()) > 6000
            or self.required != steps.keys()
            or not re.match(
                r"(?i)^\s*(?:create|implement|write|создай|реализуй|напиши)\s", task
            )
        ):
            return {}
        paths = {p for p in files(task) if p.endswith(".py")}
        if len(paths) != len(steps) or len(paths) > 8:
            return {}
        result = {}
        try:
            for name, spec in steps.items():
                (path,) = spec["outputs"]
                if (
                    path not in paths
                    or not re.fullmatch(r"[a-zA-Z]\w*\.py", path)
                    or path.startswith(("test_", "conftest."))
                    or self.ws.path(path).exists()
                ):
                    return {}
                (test,) = spec["inputs"]
                source = self.ws.path(_path(self.ws, test))
                if source.stat().st_size > 32000:
                    return {}
                tree = ast.parse(source.read_bytes())
                entries = [
                    alias.name
                    for node in tree.body
                    if isinstance(node, ast.ImportFrom)
                    and node.module == path[:-3]
                    and not node.level
                    for alias in node.names
                ]
                if (
                    len(entries) != 1
                    or not entries[0].isidentifier()
                    or not re.search(r"\b" + re.escape(entries[0]) + r"\s*\(", task)
                ):
                    return {}
                result[name] = (path, entries[0])
        except (ValueError, SyntaxError, OSError, RecursionError):
            return {}
        return dict(sorted(result.items(), key=lambda item: task.index(item[1][0])))

    def next_module(self, graph, missing, orchestration):
        from src.harness.direct_build import Target, available

        if not self.ws.changed <= self.outputs:
            return None
        ready = set(graph.ready())
        for name, (path, entry) in self.modules.items():
            if name not in ready:
                continue
            if name not in missing or path in self.attempted or path in self.ws.changed:
                continue
            spec = Target(path, entry, name, tuple(sorted(self.ws.changed)))
            if available(orchestration, spec):
                return spec
        return None

    def note(self, action, reason, **data):
        self.events.append(
            dict(action=action, reason=reason, revision=self.ws.revision, **data)
        )
        self.events = self.events[-64:]

    def cards(self, plan, failures):
        ws = self.ws
        steps = self.owner.config.get("swarm_steps") or {}
        cards = []
        for name in dict.fromkeys(
            [*steps, *sorted(self.required), *sorted(set(ws.checks) - self.initial)]
        ):
            step = steps.get(name, {})
            state = (
                "failed"
                if name in failures
                else "passed"
                if name in ws.passed and ws.revision == ws.verified_revision
                else "pending"
            )
            cards.append(
                {
                    "check": name,
                    "owner": "main",
                    "outputs": step.get("outputs", []),
                    "needs": step.get("needs", []),
                    "state": state,
                    "revision": ws.revision,
                    "origin": "registered" if name in self.initial else "agent",
                }
            )
        known = {p for card in cards for p in card["outputs"]}
        for item in plan[:12]:
            for path in sorted(files(item) - known)[:4]:
                try:
                    _path(ws, path)
                except (ValueError, OSError):
                    continue
                known.add(path)
                suites = self.controller.checks_for(path) if self.controller else []
                cards.append(
                    {
                        "owner": "main",
                        "outputs": [path],
                        "state": "related" if suites else "unmapped",
                        "check": None,
                        **({"related_checks": suites} if suites else {}),
                        "origin": "plan",
                        "revision": ws.revision,
                    }
                )
        return cards

    def choose(self, missing, graph, *, verify, failed):
        """Deterministic subset of the action policy. Never schedule an agent's own command."""
        ws = self.ws
        if not self.enabled or not ws.changed or not missing or failed:
            return None
        for name in missing:
            if (
                name not in self.initial
                or tuple(ws.checks.get(name, ())) != self.commands.get(name)
                or name not in self.required
                or (name, ws.revision) in self.scheduled
            ):
                continue
            if graph and graph.plan:
                if graph.damaged:
                    return None
                if name in graph.plan:
                    step = graph.plan[name]
                    if not set(step["needs"]) <= ws.passed:
                        continue
                    try:
                        if not all(
                            ws.path(_path(ws, p)).is_file() for p in step["outputs"]
                        ):
                            continue
                    except (OSError, ValueError):
                        return None
                    if not verify and not set(step["outputs"]) & ws.changed:
                        continue
                elif not set(graph.plan) <= ws.passed:
                    continue
                return name
            if verify and len(missing) == 1:
                return name
        return None

    def snapshot(self):
        try:
            return {
                p: self.ws.file_digest(_path(self.ws, p))
                for p in self.refs
                if self.ws.path(p).is_file() and self.ws.path(p).stat().st_size <= 16000
            }
        except (OSError, ValueError):
            return {}

    def snapshot_stale(self, names, *, completion=False):
        from src.harness.acceptance import tree_digest

        from .branches import BranchStore, sha

        ws = self.ws
        receipts = ws.acceptance_snapshots
        if self.source == "host" and names - receipts.keys():
            return True
        sealed = names & receipts.keys()
        control = self.controller if completion else None
        if not sealed:
            return bool(control and control.stale())
        try:
            files = BranchStore(ws, self.owner.control, {}).files(ws)
            if not ws.inventory_complete:
                return True
            live = {p: sha(data) for p, data in files.items()}
            if control and control.stale(live):
                return True
            tree = tree_digest(live)
            return any(
                receipts[key] != (ws.revision, tuple(ws.checks[key]), tree)
                or key in self.commands
                and self.commands[key] != tuple(ws.checks[key])
                for key in sealed
            )
        except (OSError, ValueError, KeyError, TypeError):
            return True

    async def verify(self, name, result):
        from src.harness.verification import differential

        if not self.refs or not result.get("ok") or result.get("swarm_disputed"):
            return result
        ws, control = self.ws, self.owner.control
        revision = ws.revision
        if control.version() or control.pending or control.expired():
            return result
        before = self.snapshot()
        for path, ref in self.refs.items():
            if path not in ws.changed and (self.source != "host" or path not in before):
                continue
            passed = None
            if (
                path in before
                and not control.pause
                and not control.is_cancelled("main")
            ):
                try:
                    data = ws.path(_path(ws, path)).read_bytes()
                    if hashlib.sha256(data).hexdigest() == before[path]:
                        remaining = (
                            control.deadline_at - time.time()
                            if control.deadline_at
                            else 5
                        )
                        if remaining > 0:
                            async with asyncio.timeout(min(5, remaining)):
                                passed = await differential(ws, data.decode(), ref)
                except (
                    OSError,
                    ValueError,
                    TypeError,
                    OverflowError,
                    TimeoutError,
                    RecursionError,
                ):
                    pass
            if (
                control.version()
                or control.pending
                or control.expired()
                or control.pause
                or control.is_cancelled("main")
                or ws.revision != revision
                or self.snapshot() != before
                or self.snapshot_stale({name})
            ):
                self.note("reference", "stale", check=name)
                self.proofs.clear()
                return {
                    **result,
                    "ok": False,
                    "swarm_disputed": True,
                    "output": "State changed during cross-check. Verify again.",
                }
            self.note(
                "reference",
                "unavailable" if passed is None else "match" if passed else "conflict",
                check=name,
                source=self.source,
                digest=before.get(path),
            )
            if passed is not True:
                if passed is False and self.source == "host" and self.experience:
                    try:
                        self.experience.invalidate(path, before[path])
                    except (OSError, ValueError):
                        self.note("abstain", "revocation_storage_unavailable")
                self.proofs.pop(path, None)
                self.blocked[path] = (revision, before.get(path), passed is False)
                if passed is False:
                    return {
                        **result,
                        "ok": False,
                        "swarm_disputed": True,
                        "output": f"Reference disagreement in {path} ({ref.function}). Repair and recheck.",
                    }
                return {
                    **result,
                    "swarm_disputed": True,
                    "output": str(result.get("output", ""))
                    + "\nReference unavailable. No reusable evidence.",
                }
            self.blocked.pop(path, None)
            self.proofs[path] = (revision, before[path], name)
        return result

    def scope(self):
        ws = self.ws
        if (
            ws.verified_revision != ws.revision
            or not ws.passed
            or self.required - ws.passed
        ):
            return "unverified"
        if not self.initial & ws.passed:
            return "self_checked"
        if (
            not self.blocked
            and self.source == "host"
            and ws.changed
            and ws.changed == self.proofs.keys() == self.refs.keys()
            and not self.owner.control.version()
            and not self.owner.control.pending
            and not self.owner.control.expired()
            and not self.owner.control.pause
            and not self.owner.control.is_cancelled("main")
        ):
            now = self.snapshot()
            if all(
                p in now
                and (rev, digest) == (ws.revision, now[p])
                and name in ws.passed & self.initial
                for p, (rev, digest, name) in self.proofs.items()
            ):
                return "host_checked"
        return "registered_only"

    def stale(self):
        if self.snapshot_stale(self.ws.passed, completion=True):
            return True
        now = self.snapshot()
        return any(
            rev == self.ws.revision and now.get(path) != digest
            for path, (rev, digest, _) in self.proofs.items()
        )

    def unresolved(self):
        return any(rev == self.ws.revision for rev, _, _ in self.blocked.values())

    def outcomes(self, search, scope):
        """Measure prepared and returned handoffs separately. A preview is not a causal effect."""
        trace = search.trace if search else ()
        returned = {e["actor"] for e in trace if e["kind"] == "branch-return"}
        edges = [
            dict(e, returned=e["actor"] in returned)
            for e in trace
            if e["kind"] == "exchange-input"
        ]
        strategies = {
            k: self.owner.config.get(k)
            for k in (
                "swarm_policy",
                "swarm_exchange",
                "swarm_recovery",
                "swarm_coevolution",
                "swarm_collective",
                "swarm_continual",
                "swarm_direct_build",
                "swarm_uncertainty",
                "swarm_panel_errors",
            )
        }
        strategies["swarm_uncertainty"] = strategies["swarm_uncertainty"] is True
        strategies["swarm_panel_errors"] = self.owner.config.get(
            "swarm_panel_errors", 1
        )
        strategies["swarm_reference_peer"] = self.owner.config.get(
            "swarm_reference_peer", "answer"
        )
        verdicts = [e for e in self.events if e["action"] == "reference"]
        return {
            "configured": strategies,
            "controller": self.controller.report() if self.controller else None,
            "edges": edges[-64:],
            "claims": [e for e in trace if e["kind"] in {"claim", "claim-skip"}][-96:],
            "prepared_edges": len(edges),
            "returned_edges": sum(e["returned"] for e in edges),
            "reference_matches": sum(e["reason"] == "match" for e in verdicts),
            "reference_conflicts": sum(e["reason"] == "conflict" for e in verdicts),
            "scope": scope,
            "gate": "verified_files" if scope == "host_checked" else "quarantine",
            "skipped": [
                k
                for k, v in (
                    ("no_registered_contract", not self.required),
                    ("no_unique_topology", self.origin == "none"),
                    ("no_external_reference", self.source != "host"),
                    ("no_worker_budget", self.bound and not search),
                )
                if v
            ],
        }
