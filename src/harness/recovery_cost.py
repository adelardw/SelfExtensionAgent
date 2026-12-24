"""Price checked recovery from remaining resources, without a routing model.

Prices are estimates, not permissions. The scheduler, provider and verifier
remain authoritative. Only aggregate costs and categories enter the trace.
"""

from __future__ import annotations

import ast
import json
import math
import time
from dataclasses import dataclass, replace

from src.coding.swarm_utility import signature

from .action_policy import Room


@dataclass(frozen=True)
class Quote:
    tokens: int
    calls: int
    seconds: float
    usd: float


def choose(record, room, funds, values, costs, *, stage):
    """Select the greatest net utility, with an explicit opportunity to stop."""
    scores = {"return": 0.0}
    excluded = {}
    for action, q in costs.items():
        ratios = []
        for field, need, left in (
            ("calls", q.calls, room.workers),
            ("tokens", q.tokens, room.tokens),
            ("seconds", q.seconds, room.seconds),
            ("usd", q.usd, funds),
        ):
            if need > left:
                excluded[action] = field
                break
            ratios.append(need / left if left else 0)
        else:
            # Positive prices also matter when the caller provides a large budget.
            penalty = 0.28 * max(ratios) + 0.055 * q.calls + q.tokens / 36000
            scores[action] = round(values[action] - penalty, 6)
    selected = max(scores, key=scores.get)
    record(
        "recovery-choice",
        stage=stage,
        selected=selected,
        scores=scores,
        excluded=excluded,
        costs={k: vars(v) for k, v in costs.items()},
        tokens=room.tokens,
        calls=room.workers,
        seconds=None if math.isinf(room.seconds) else int(room.seconds),
        usd=None if math.isinf(funds) else round(funds, 8),
    )
    return selected


def numeric_edits(source, name, *, joint=False):
    """Offer small algebraic edits, never synthesize an answer from a test result."""
    try:
        tree = ast.parse(source)
    except (ValueError, SyntaxError, RecursionError):
        return
    matches = [
        f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name
    ]
    if len(matches) != 1 or matches[0].decorator_list:
        return
    fn = matches[0]
    # Avoid shadowed builtins, injected names and any additional scopes.
    reserved = {"sum", "math", "_recovery_math"}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Store)
            and node.id in reserved
            or isinstance(node, ast.Name)
            and node.id == "_recovery_math"
            or isinstance(node, ast.arg)
            and node.arg in reserved
            or isinstance(node, (ast.ClassDef, ast.FunctionDef))
            and node.name in reserved
            or isinstance(node, ast.alias)
            and (node.asname or node.name) in reserved | {"*"}
            and not (node.name == "math" and node.asname is None)
        ):
            return
    if fn.body[0].lineno == fn.lineno or any(
        isinstance(
            n,
            (
                ast.Lambda,
                ast.ClassDef,
                ast.AsyncFunctionDef,
                ast.Global,
                ast.Nonlocal,
                ast.Yield,
                ast.YieldFrom,
            ),
        )
        or (isinstance(n, ast.FunctionDef) and n is not fn)
        for n in ast.walk(fn)
    ):
        return
    start = int(ast.get_docstring(fn) is not None)
    if start >= len(fn.body):
        return
    line = fn.body[start].lineno - 1
    lines = source.encode().splitlines(keepends=True)
    indent = lines[line][: fn.body[start].col_offset]
    if indent.strip():
        return

    def unary(n, func):
        return (
            isinstance(n, ast.Call)
            and len(n.args) == 1
            and not isinstance(n.args[0], ast.Starred)
            and not n.keywords
            and ast.unparse(n.func) == func
        )

    def one(n):
        return (
            isinstance(n, ast.Constant)
            and type(n.value) in (float, int)
            and n.value == 1
        )

    def square_base(n):
        if one(n):
            return "1.0"
        if isinstance(n, ast.BinOp) and isinstance(n.left, ast.Name):
            if (
                isinstance(n.op, ast.Mult)
                and isinstance(n.right, ast.Name)
                and n.right.id == n.left.id
            ):
                return n.left.id
            if (
                isinstance(n.op, ast.Pow)
                and isinstance(n.right, ast.Constant)
                and n.right.value == 2
            ):
                return n.left.id

    def rewrite(n):
        if joint and unary(n, "math.sqrt"):
            arg = n.args[0]
            if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Add):
                x, y = square_base(arg.left), square_base(arg.right)
                if x and y:
                    return "scaled-pair", f"_recovery_math.hypot({x}, {y})"
        if (
            joint
            and isinstance(n, ast.BinOp)
            and isinstance(n.op, ast.Sub)
            and one(n.left)
            and unary(n.right, "math.exp")
        ):
            return (
                "negative-expm1",
                f"(-_recovery_math.expm1({ast.unparse(n.right.args[0])}))",
            )
        if (
            isinstance(n, ast.BinOp)
            and isinstance(n.op, ast.Sub)
            and one(n.right)
            and unary(n.left, "math.exp")
        ):
            return "expm1", f"_recovery_math.expm1({ast.unparse(n.left.args[0])})"
        if unary(n, "math.log"):
            arg = n.args[0]
            if (
                isinstance(arg, ast.BinOp)
                and isinstance(arg.op, ast.Add)
                and one(arg.left)
            ):
                return "log1p", f"_recovery_math.log1p({ast.unparse(arg.right)})"
        if (
            isinstance(n, ast.BinOp)
            and isinstance(n.op, ast.Add)
            and all(unary(v, "sum") or unary(v, "math.fsum") for v in (n.left, n.right))
        ):
            a, b = (ast.unparse(v.args[0]) for v in (n.left, n.right))
            return (
                "joint-sum",
                f"_recovery_math.fsum(_v for _seq in ({a}, {b}) for _v in _seq)",
            )
        if unary(n, "math.sqrt") and unary(n.args[0], "sum"):
            arg = n.args[0].args[0]
            if isinstance(arg, ast.GeneratorExp) and len(arg.generators) == 1:
                g = arg.generators[0]
                v = arg.elt
                if (
                    not g.ifs
                    and not g.is_async
                    and isinstance(g.target, ast.Name)
                    and isinstance(v, ast.BinOp)
                    and isinstance(v.op, ast.Mult)
                    and all(
                        isinstance(z, ast.Name) and z.id == g.target.id
                        for z in (v.left, v.right)
                    )
                ):
                    return (
                        "scaled-norm",
                        f"_recovery_math.hypot(*{ast.unparse(g.iter)})",
                    )
        if unary(n, "sum"):
            return "compensated-sum", f"_recovery_math.fsum({ast.unparse(n.args[0])})"

    for node in ast.walk(fn):
        if (
            not isinstance(node, (ast.BinOp, ast.Call))
            or node.lineno - 1 < line
            or node.lineno != node.end_lineno
        ):
            continue
        change = rewrite(node)
        if change:
            method, expr = change
            changed = lines.copy()
            i = node.lineno - 1
            changed[i] = (
                lines[i][: node.col_offset]
                + expr.encode()
                + lines[i][node.end_col_offset :]
            )
            changed.insert(line, indent + b"import math as _recovery_math\n")
            yield method, b"".join(changed).decode()


class Recovery:
    """One edit. Observe whole-wave cost including the independent checks it triggers."""

    def __init__(self, router):
        self.router = router
        self.s = router.search
        self.times = {}
        self.measured = {}
        self.blocked = {}
        self.stalls = 0
        self.active = None
        self.feedback = getattr(self.s, "evidence", None)
        self.exchange = self.s.o.harness.config.get("swarm_exchange", "legacy")
        self.tried_pair = False
        self.used_handoff = False
        self.control = bool(getattr(getattr(getattr(self.s, "joint", None),
                                            "collective", None), "control", False))
        self.uncertain = set()
        self.reprobed = set()
        self.delivered = set()
        self.packet_start = 0
        self.evolution = None
        if self.feedback and self.s.o.harness.config.get("swarm_evolution") is True:
            from .evolution_runtime import Evolution

            self.evolution = Evolution(router)

    def category(self, actor, fallback):
        if self.feedback:
            if self.s.path.endswith(".lean") and fallback == "logic":
                fallback = "proof"
            elif self.feedback.observed_kind(actor) == "numeric":
                fallback = "numeric"
        refs = getattr(self.s.project, "references", None)
        if refs:
            names, shared = refs.failures_by_actor.get(actor, ((), False))
            if shared:
                return "shared"
            if names and any(
                c.approximate and set(c.names).intersection(names) for c in refs.panel
            ):
                return "numeric"
        return fallback

    def snapshot(self):
        o = self.s.o
        b = o.policy.budget
        return b.spent, b.aux_calls, time.monotonic(), getattr(o.model, "cost", 0.0)

    def price(self, category, action, jobs):
        cfg = self.s.o.harness.config
        n = len(jobs)
        size = sum(
            len(json.dumps(j.context, ensure_ascii=False).encode())
            + len(j.instruction.encode())
            for j in jobs
        )
        tokens = n * (1250 + len(self.s.task.encode()) // 3) + size // 3
        key = self.router.key(category)
        samples, _, total = self.router.table.get(key, {}).get(action, (0, 0, 0))
        if samples and total:
            tokens = round((tokens * 2 + total) / (2 + samples))
        if action in self.measured:
            tokens = round((tokens + 2 * self.measured[action]) / 3)
        tokens = max(n * 800, tokens)
        seconds = max(5.0, self.times.get(action, 12.0 * n)) + 2.0
        if action == "pair":
            # Pair members still pay for both prompts and decodes. A cold
            # coalition must not hide an expensive known member.
            members = [
                self.price(category, role, [job])
                for role, job in zip(("repair", "independent"), jobs, strict=True)
            ]
            tokens = max(tokens, sum(q.tokens for q in members))
            seconds = max(seconds, max(q.seconds for q in members))
        rate = max(
            float(cfg.get(k, default))
            for k, default in (
                ("max_input_usd_per_million", 0.30),
                ("max_output_usd_per_million", 2),
            )
        )
        return Quote(tokens, n, round(seconds, 2), round(tokens * rate / 1e6, 9))

    def with_check(self, price):
        # The first eligible checked draft can trigger a blind reference
        # and a corroboration. Price one extra call per model wave while
        # pending. Optional checks always retain their own gates.
        project = getattr(self.s, "project", None)
        refs = getattr(project, "references", None)
        if not getattr(refs, "pending", None) or refs.attempted:
            return price
        from .recursive import Job

        extra = self.price(
            self.router.category, "reference", [Job("reason", {}, "low", "")]
        )
        return Quote(
            price.tokens + extra.tokens,
            price.calls + 1,
            price.seconds + extra.seconds,
            round(price.usd + extra.usd, 9),
        )

    def select(self, stage, values, costs):
        o = self.s.o
        limit = o.harness.config.get("max_cost_usd")
        funds = (
            math.inf
            if limit is None
            else max(
                0.0,
                float(limit)
                - o.parent_usd
                - getattr(o.model, "cost", 0.0)
                - getattr(o.model, "reserved", 0.0),
            )
        )
        room = Room.read(o)
        # Capacity counts workers. An optional reference uses an auxiliary
        # slot, but need not block local repair when no such slot is left.
        if stage == "decomposition":
            room = replace(room, workers=min(room.workers, self.s.capacity()))
        if stage != "local":
            costs = {
                k: self.with_check(v) if room.workers > v.calls else v
                for k, v in costs.items()
            }
        return choose(self.s.record, room, funds, values, costs, stage=stage)

    def start(self, action, category, anchor=None):
        self.active = (action, category, anchor, self.snapshot())

    def finish(self, results):
        if self.active is None:
            return
        action, category, anchor, start = self.active
        self.active = None
        tokens, calls, elapsed, usd = (
            max(0.0, a - b) for a, b in zip(self.snapshot(), start, strict=True)
        )
        good = [r for r in results if r and r.passed]
        progress = bool(good) or any(
            r and anchor and r.checks > anchor.checks for r in results
        )
        measurable = True
        if anchor:
            if self.feedback:
                progress = self.feedback.assess(anchor, results, action)
                if self.evolution:
                    self.evolution.observe(action, results, self.feedback)
                if getattr(self.s, "joint", None):
                    archive = getattr(self.s.joint, "archive", None)
                    if archive:
                        archive.inherit(results, self.feedback.last["outcomes"])
                    allocation = getattr(self.s.joint, "allocation", None)
                    if allocation:
                        allocation.settle(self.feedback, anchor, results, self.s.record)
                    if collective := getattr(self.s.joint, "collective", None):
                        collective.finish(results, self.feedback, tokens)
                    self.s.joint.outcome(results, self.feedback)
            roles = ("repair", "independent") if action == "pair" else (action,)
            key = self.failure_key(anchor)
            if self.control and self.feedback and action in {"repair", "independent", "pair"}:
                outcomes = self.feedback.last["outcomes"]
                trace = self.s.trace[self.packet_start:]
                recipients = {e["actor"]: e.get("mode") for e in trace if e["kind"] == "delivery"}
                for e in trace:
                    if e["kind"] == "exchange-input" and e["actor"] in recipients:
                        self.delivered.add((key, e["edge"], e["source"], recipients[e["actor"]]))
                measured = [(role, status) for role, status in zip(roles, outcomes)
                            if status not in {"unknown", "unavailable"}]
                measurable = len(measured) == len(roles)
                if not measurable:
                    self.uncertain.add(key)
                    self.s.record("recovery-unmeasured", slots=len(roles) - len(measured),
                                  retry_available=key not in self.reprobed)
                roles = tuple(role for role, status in measured
                              if status in {"repeat", "regression", "stalled"})
            if not progress:
                self.stalls += 1
                if roles:
                    self.blocked.setdefault(key, set()).update(roles)
            else:
                self.stalls = 0
                self.uncertain.discard(key)
        if (calls or tokens) and action != "components":
            self.measured[action] = int(tokens)
            self.times[action] = elapsed
        if results and all(results) and measurable:
            self.router.observe(action, start[0], [r.source for r in good], category)
        self.s.record(
            "recovery-result",
            action=action,
            category=category,
            calls=int(calls),
            tokens=int(tokens),
            seconds=round(elapsed, 3),
            usd=round(usd, 9),
            passed=bool(good),
            progress=progress,
            stalls=self.stalls,
        )

    async def local(self, source):
        from .recursive import Candidate
        from .repair_policy import local_proposal

        s = self.s
        if s.expected or not s.current():
            return
        category = self.router.category
        candidates = []
        proposal = local_proposal(source, self.router.error, s.path)
        if proposal:
            candidates.append(("syntax-import", proposal))
        if (self.control and getattr(s, "stage_preview", False)
                and s.path.endswith(".py") and len(s.checks) == 1
                and self.feedback and s.checks[0] in self.feedback.seeded
                and s.o.harness.config.get("swarm_operator_repair", True) is True):
            from .operator_repair import unique_repair

            alternative = await unique_repair(self, source)
            if alternative:
                candidates.append(("operator", alternative))
        # Never use an assertion or a model-produced error string as a contract.
        refs = getattr(s.project, "references", None)
        if refs and refs.panel and s.path.endswith(".py"):
            from itertools import islice

            from .reference_math import definitions

            for spec in islice(definitions(s.task), 4):
                if (
                    spec.relation != "~="
                    or "real" not in spec.domain
                    or spec.name
                    not in refs.failures_by_actor.get("main", ((), False))[0]
                ):
                    continue
                prefix, _, name = spec.name.rpartition(".")
                if prefix and prefix != s.path[:-3].replace("/", "."):
                    continue
                candidates.extend(
                    islice(
                        numeric_edits(
                            source, name, joint=getattr(refs, "joint", False)
                        ),
                        2,
                    )
                )
                if len(candidates) >= 2:
                    break
        for method, text in candidates[:2]:
            if not s.current() or s.digest_seen(text):
                continue
            if (
                self.select("local", {"local": 0.84}, {"local": Quote(0, 0, 6, 0.0)})
                == "return"
            ):
                break
            self.start("local", category)
            await s.evaluate("local-" + method, text)
            checked = text in s.contract_checks
            self.finish(
                [
                    Candidate("local-" + method, text, text in s.passing)
                    if checked
                    else None
                ]
            )
            s.record("recovery-local", method=method, passed=text in s.passing)
            if text in s.passing:
                return text

    def component_wave(self, jobs):
        # The decomposition comparison is a first-wave estimate. Reprice
        # each actual batch before any of its subgroups can be dispatched.
        category = self.router.category
        value = self.router.utilities(category, {"components": 0.74})[0]["components"]
        price = self.price(category, "components", jobs)
        selected = self.select(
            "component-wave", {"components": value}, {"components": price}
        )
        return selected == "components"

    def components(self):
        # Choosing whole-file search here still requires a wave quote before
        # any dispatch. Reserve at least two workers for actual decomposition.
        from .recursive import Job

        category = self.router.category
        source = self.s.failed[0][1]
        one = Job("repair", {"draft": source, "failure": self.router.error}, "low", "")
        part = Job("implement", {"draft": source[: len(source) // 2]}, "low", "")
        options = {"components": [part, part], "repair": [one]}
        values = self.router.utilities(category, {"components": 0.74, "repair": 0.49})[
            0
        ]
        if category in ("numeric", "boundary", "syntax", "api", "shape"):
            values["repair"] += 0.24
        costs = {k: self.price(category, k, v) for k, v in options.items()}
        return self.select("decomposition", values, costs) == "components"

    def failure_key(self, anchor):
        if self.feedback:
            from .failure_feedback import key

            return key(anchor.error)
        return signature(anchor.error)

    def wave(self, anchor, jobs, category, *, parent="main"):
        from .recursive import Job

        s = self.s
        fix = next((j for j in jobs if j.role == "repair"), None)
        other = next((j for j in jobs if j.role in ("reason", "implement")), None)
        if anchor.error.startswith(
            ("Check an earlier module.", "Project relation unavailable")
        ):
            s.record("recovery-yield", reason="owner-context")
            return []
        if not fix and not other:
            return []
        # Even a single available slot can switch methods after a stalled retry.
        if not other and (self.stalls or category in ("shared", "proof")):
            other = Job(
                "reason",
                {},
                "medium",
                "Re-derive from the contract using a different algorithm. Preserve the API.",
            )
        if getattr(s, "batch_targets", ()) or (s.project and s.project.multi):

            def scope(job):
                if job:
                    return replace(
                        job,
                        instruction=job.instruction
                        + " Repair only the target module. Preserve sibling imports and interfaces.",
                    )

            fix, other = scope(fix), scope(other)
        if self.feedback:
            if fix:
                fix = self.feedback.prepare(anchor, fix, independent=False)
            if other:
                other = self.feedback.prepare(anchor, other, independent=True)
        choices = {}
        if fix:
            choices["repair"] = [fix]
        if other:
            choices["independent"] = [other]
        if fix and other and len(jobs) >= 2:
            choices["pair"] = [fix, other]
        key = self.failure_key(anchor)
        blocked = self.blocked.get(key, set())
        plausible = {
            action: batch
            for action, batch in choices.items()
            if not blocked.intersection(
                ("repair", "independent") if action == "pair" else (action,)
            )
        }
        # A failed pair exhausted its two individual methods. A new, checked
        # sibling observation can justify one synthesis, never a blind repeat.
        issues = fix.context.get("possible_issues", {}) if fix else {}
        handoff = issues.get("peer_evidence") or issues.get("parent_evidence")
        if self.control:
            handoff = any(
                (key, field, issues[field]["actor"], "repair") not in self.delivered
                for field in ("peer_evidence", "parent_evidence") if field in issues
            )
        retry = key in self.uncertain and key not in self.reprobed
        if key in self.uncertain:
            # One more *proposal* through ordinary pricing, never replay a tool.
            plausible.pop("pair", None)
            if not retry:
                plausible.clear()
            for method, (job,) in list(plausible.items()):
                plausible[method] = [replace(job, instruction=job.instruction +
                    " Previous proposal could not be measured. Rebuild a complete, parseable result."
                    " Preserve every required interface. Check the output format first.")]
        if (
            self.exchange != "legacy"
            and handoff
            and key not in self.reprobed
            and not self.used_handoff
            and self.stalls == 1
            and not plausible
        ):
            plausible["repair"] = [fix]
        if self.stalls >= 2:
            plausible = {}
        if blocked or not plausible:
            s.record(
                "recovery-stall",
                category=category,
                blocked=sorted(blocked),
                stalls=self.stalls,
            )
        prior = {"repair": 0.63, "independent": 0.45, "pair": 0.69}
        if category in ("syntax", "api", "types", "boundary", "shape"):
            prior["repair"] = 0.84
        if category in ("proof", "shared"):
            prior["independent"] = 0.78
        if category == "numeric":
            prior["repair"] = 0.80
        if category == "logic" and len(s.checks) > 1 and anchor.checks == 0:
            prior["pair"] = 0.88
        if self.stalls and "independent" in plausible:
            prior["independent"] += 0.18
        if category == "numeric":
            hint = (
                "Check intermediate range and cancellation. Prefer stable standard library primitives, "
                "combine terms before rounding and scale before squaring. Preserve all public signatures."
            )
            for action, batch in plausible.items():
                plausible[action] = [
                    replace(j, instruction=j.instruction + " " + hint) for j in batch
                ]
        values, support, _ = self.router.utilities(
            category, {k: prior[k] for k in plausible}
        )
        if (
            self.exchange != "legacy"
            and "pair" in values
            and not self.tried_pair
            and not self.control
            # Without evidence, a single repair is cheaper. Only pay an
            # exploration premium after a stall or multiple failed contracts.
            and (
                self.exchange != "auto"
                or self.stalls
                or len(s.checks) - anchor.checks > 1
            )
            and category in {"counterexample", "logic", "shared", "proof"}
            and Room.read(s.o).workers >= 3
        ):
            # One cold-start exploration opportunity. Shrink with real evidence,
            # keep all four prices and leave a worker slot for integration.
            bonus = 0.16 / math.sqrt(1 + support["pair"])
            values["pair"] += bonus
            s.record(
                "recovery-exploration",
                category=category,
                bonus=round(bonus, 5),
                support=support["pair"],
            )
        # Genetic and archive recommendations come from overlapping evidence.
        # Limit the *combined* change to the prior before pricing the jobs.
        initial = values.copy()
        if self.evolution and plausible:
            self.evolution.suggest(
                anchor,
                category,
                self.stalls or handoff,
                values,
                explore=not self.tried_pair and Room.read(s.o).workers >= 3,
            )
        joint = getattr(s, "joint", None)
        if joint and plausible:
            joint.price(parent, anchor, values, bool(self.stalls or handoff))
        archive = getattr(joint, "archive", None)
        graph = None
        if (
            archive
            and plausible
            and self.feedback
            and self.feedback.seeded
            and len(s.checks) == 1
        ):
            graph = archive.graph(
                values, parent, anchor, issues, self.feedback.ledger, s.checks[0]
            )
        if self.control and values:
            for action, old in initial.items():
                values[action] = old + max(-0.06, min(0.06, values[action] - old))
            s.record("proposal-prior", changes={k: round(v - initial[k], 4)
                                               for k, v in values.items()})
        allocation = getattr(joint, "allocation", None)
        plans = {}
        collective = getattr(joint, "collective", None)
        if allocation:
            from functools import partial

            from .hypothesis_game import allocate

            bid = partial(collective.bid, category) if collective else None
            plans = allocate(allocation, s, anchor, plausible, values, bid=bid, normalized=self.control)
        if collective:
            candidates = collective.plan(
                self.router, category, parent, anchor, plausible, values, plans
            )
        costs = {k: self.price(category, k, v) for k, v in plausible.items()}
        selected = self.select("wave", values, costs)
        if selected == "return":
            return []
        if plans:
            allocation.commit(plans[selected], s.record)
        if graph:
            vertical, peer, failed, proposed, operation = graph
            archive.pending = selected
            archive.graphs[vertical, peer, selected] += 1
            archive.visits[failed] += len(plausible[selected])
            s.record(
                "branch-graph",
                proposed=proposed,
                operation=operation if proposed == selected else "override",
                parent=parent,
                vertical=vertical,
                peer=peer,
                action=selected,
                remaining=len(failed),
                width=len(plausible[selected]),
            )
        if selected == "pair":
            self.tried_pair = True
        if handoff and not self.control:
            self.used_handoff = True
        if retry:
            self.reprobed.add(key)
            s.record("recovery-reprobe", action=selected)
        self.packet_start = len(getattr(s, "trace", ()))
        self.start(selected, category, anchor)
        jobs = (
            joint.prepare(parent, anchor, plausible[selected])
            if joint
            else plausible[selected]
        )
        return collective.dispatch(candidates[selected], jobs) if collective else jobs
