"""Discover editable units from public interfaces. Only a host verdict accepts an assembly."""

from __future__ import annotations

import ast
import asyncio
import re
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from textwrap import dedent, indent

from src.coding.swarm_components import _join, _parse, _references, components
from src.coding.swarm_context import excerpt
from src.coding.swarm_evidence import lean_binders

from .recovery import fingerprint
from .recursive import Candidate, Job


@dataclass(frozen=True)
class Unit:
    name: str
    signature: str
    needs: tuple[str, ...] = ()


def discover(source, task):
    """Infer components from code, or recover plain signatures from a broken draft's contract."""
    try:
        module = _parse("", source)
        if module:
            names = set(module.definitions)
            edges = {
                k: names.intersection(_references(v))
                for k, v in module.definitions.items()
            }
            units = [
                Unit(
                    g[0],
                    ast.unparse(module.definitions[g[0]].args),
                    tuple(sorted(edges[g[0]] - {g[0]})),
                )
                for g in components(edges)
                if len(g) == 1
            ]
            if 2 <= len(units) <= 32 and all(
                len(u.signature) <= 190 and len(u.name) <= 56 for u in units
            ):
                return source, units
    except (SyntaxError, ValueError, RecursionError, TypeError):
        pass
    # No evaluation of text from the request. Plain identifiers only.
    specs = re.findall(
        r"\bdef ([A-Za-z_]\w{0,55})\(([A-Za-z_][\w ,]{0,150})\)", task[:6000]
    )
    if not 2 <= len(specs) <= 32 or len({k for k, _ in specs}) != len(specs):
        return None
    stub = "\n".join(
        f"def {name}({args}):\n    raise NotImplementedError\n" for name, args in specs
    )
    try:
        compile(stub, "<interfaces>", "exec")
    except (SyntaxError, ValueError):
        return None
    return stub, [Unit(name, args) for name, args in specs]


def goals(task):
    """Split only unambiguous top-level conjuncts, preserving order."""
    header = task.rsplit("theorem ", 1)[-1].partition(":= by")[0].strip()
    name = re.match(r"[A-Za-z_]\w*\s+", header)
    block = lean_binders(header[name.end() :]) if name else None
    if not block:
        return ()
    out = block[1]
    if len(out) > 1400 or re.search(r"[∀∃→↔∨]|:=|--|/-|\b(?:let|if|match|fun)\b", out):
        return ()
    stack = []
    parts = []
    start = 0
    for i, c in enumerate(out):
        if c in "([{⟨":
            stack.append(")]}⟩"["([{⟨".index(c)])
        elif c in ")]}⟩":
            if not stack or stack.pop() != c:
                return ()
        elif c == "∧" and not stack:
            parts.append(out[start:i].strip())
            start = i + 1
    parts.append(out[start:].strip())
    return tuple(parts) if not stack and 2 <= len(parts) <= 6 and all(parts) else ()


def assemble(bodies):
    """Each fragment is scoped to one goal, checked together against the original statement."""
    if len(bodies) < 2 or any(not t.strip() or len(t) > 3000 for t in bodies):
        return ""

    def build(rest, level):
        if len(rest) == 1:
            return indent(dedent(rest[0].strip("\n")), level)
        return (
            level
            + "constructor\n"
            + level
            + "·\n"
            + indent(dedent(rest[0].strip("\n")), level + "  ")
            + "\n"
            + level
            + "·\n"
            + build(rest[1:], level + "  ")
        )

    return build(bodies, "  ") + "\n"


def proof_options(parts, reference):
    """Bounded Lean search with independently backtracking goals. Names only."""
    rows = re.split(r"\n(?=\S)", reference[:4800])
    result = []
    for part in parts:
        names = []
        tokens = set(re.findall(r"\w{2,}", part))
        for row in sorted(
            rows, key=lambda s: -len(tokens.intersection(re.findall(r"\w{2,}", s)))
        ):
            m = re.match(r"(?:theorem|lemma) ([A-Za-z_][A-Za-z0-9_']*)\s", row)
            if (
                m
                and m[1] not in names
                and tokens.intersection(re.findall(r"\w{2,}", row))
            ):
                names.append(m[1])
        rules = ", ".join(names[:5])
        tactics = ["assumption", "rfl", "omega", "constructor <;> assumption"]
        if rules:
            tactics.extend(f"simp [{n}] at * <;> omega" for n in names[:4])
            tactics.extend(
                [
                    f"solve_by_elim (maxDepth := 4) only [*, {rules}]",
                    f"simp [{rules}] at * <;> omega",
                ]
            )
            tactics.extend(
                f"apply {n} <;> first | assumption | omega" for n in names[:4]
            )
        tactics.append("simp_all <;> omega")
        result.append("solve\n" + "\n".join("| " + t for t in tactics))
    return result


def local_proof(parts, reference):
    return assemble(proof_options(parts, reference))


def forward_proof(task, reference):
    """Compose local premises into intermediate facts before bounded backchaining.

    Only existing plain identifiers are emitted. Lean checks all unification.
    """
    ident = r"[A-Za-z_][A-Za-z0-9_']*"
    header = task.rsplit("theorem ", 1)[-1].partition(":= by")[0].strip()
    goal = goals(task)
    if not goal or len(header) > 2400:
        return ""

    def binders(text):
        return re.findall(r"\((" + ident + r")\s*:\s*([^()\n]{1,140})\)", text)

    args = binders(header)
    if not 2 <= len(args) <= 12:
        return ""
    rows = re.split(r"\n(?=\S)", reference[:4800])
    rules = []
    names = []
    for row in rows:
        decl = re.match(r"(theorem|lemma|inductive) (" + ident + r")\s", row)
        if not decl:
            continue
        if decl[1] == "inductive":
            for k, body in re.findall(r"(?m)^\s*\| (" + ident + r")\b([^\n]*)", row):
                rules.append((decl[2] + "." + k, body))
        else:
            rules.append((decl[2], row))
            names.append(decl[2])
    if not names:
        return ""

    def terms(t):
        return set(re.findall(r"[A-Za-z_][A-Za-z0-9_']{1,}|[∈≤≥<>≈]", t))

    facts = []
    for name, row in rules[:18]:
        required = binders(row)
        if not 1 <= len(required) <= 4:
            continue
        used = []
        for key, kind in required:
            ranked = [
                (len(terms(kind) & terms(type_)), k == key, k)
                for k, type_ in args
                if k not in used
                and not (
                    kind.strip() in {"Nat", "Int", "Bool"}
                    and type_.strip() != kind.strip()
                )
            ]
            if not ranked:
                break
            overlap, _, chosen = max(ranked)
            if not overlap:
                break
            used.append(chosen)
        if len(used) == len(required):
            facts.append(f"  try have _derived{len(facts)} := {name} {' '.join(used)}")
    if not facts:
        return ""
    close = f"solve_by_elim (maxDepth := 4) [{', '.join(names[:6])}]"
    return "\n".join(facts[:8]) + "\n" + assemble([close] * len(goal))


def alternate_proof(task, reference):
    """Retry conjuncts with single rewrites, constructor applications and bounded arithmetic."""
    parts = goals(task)
    if not parts:
        return ""
    rows = re.split(r"\n(?=\S)", reference[:4800])
    names = []
    rewrites = []
    constructors = []
    defs = []
    for row in rows:
        m = re.match(r"(theorem|lemma|inductive|def) ([a-zA-Z_]\w*)\s", row)
        if not m:
            continue
        if m[1] == "inductive":
            constructors.extend(
                m[2] + "." + c
                for c in re.findall(r"(?m)^\s*\| ([a-zA-Z_]\w*)\b", row)[:4]
            )
        elif m[1] == "def":
            defs.append(m[2])
        elif "↔" in row:
            rewrites.append(m[2])
        else:
            names.append((m[2], row))

    header = task.rsplit("theorem ", 1)[-1].partition(":= by")[0].strip()
    parsed = lean_binders(header.split(None, 1)[-1])
    if not parsed:
        return ""
    args, _ = parsed
    answers = []
    for part in parts:
        tokens = set(re.findall(r"\w+", part))
        candidates = ["omega", "assumption", "rfl"]
        finish = (
            "simp only [" + ", ".join(rewrites[:5]) + "] at * <;> omega"
            if rewrites
            else "omega"
        )
        for rule in rewrites[:4]:
            candidates.append(f"simp only [{rule}] at * <;> omega")
        if len(rewrites) > 1 and "∈" in part:
            candidates.append(finish)
        for name, row in names[:4]:
            if (
                constructors
                and len(args) == 2
                and any(tok in part for tok in re.findall(r"\w{3,}", row))
            ):
                for c in constructors[:4]:
                    candidates.append(
                        f"apply {name} ({c} {' '.join(args)}) <;> dsimp <;> {finish}"
                    )
        for name, row in names[:10]:
            if not tokens.intersection(re.findall(r"\w{2,}", row)):
                continue
            candidates.append("rw [" + name + "] <;> rfl")
            for d in defs[:6]:
                if d in tokens:
                    candidates.append(f"rw [{name}, {d}]")
            for c in constructors[:4]:
                candidates.append(
                    f"apply {name} <;> first | (apply {c} <;> assumption) | (simp only [{', '.join(rewrites[:5])}] at * <;> omega) | assumption | omega"
                )
        answers.append("solve\n" + "\n".join("| " + t for t in candidates[:20]))
    return assemble(answers) if all(len(x) <= 3000 for x in answers) else ""


def guarded_proof(bodies, options):
    """Try a worker proof per obligation, with independent kernel backtracking."""
    return assemble(
        [
            "solve\n| (\n"
            + indent(dedent(body.strip("\n")), "    ")
            + "\n  )\n| (\n"
            + indent(option, "    ")
            + "\n  )"
            for body, option in zip(bodies, options, strict=True)
        ]
    )


def compatibility(previous, proposed):
    """Set comparison on receipts for complete artifacts under the same test plan."""
    return {
        "kept": sorted(previous.passed & proposed.passed),
        "lost": sorted(previous.passed - proposed.passed),
        "gained": sorted(proposed.passed - previous.passed),
        "unresolved": sorted(proposed.failed),
    }


def normalize(reply, unit):
    """Move ordinary imports inside the returned function. Ignore unrelated definitions."""
    if len(reply.encode()) > 16000:
        return ""
    try:
        tree = ast.parse(reply)
        matches = [
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == unit.name
        ]
        if len(matches) != 1 or matches[0].decorator_list:
            return ""
        node = matches[0]
        imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        node.body = imports + node.body
        return ast.unparse(node)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return ""


def graft(source, reply, name):
    """Transplant just a body into the original lexical module and recheck all calls."""
    try:
        base = _parse("", source)
        if not base or name not in base.definitions or len(reply.encode()) > 16000:
            return None
        tree = ast.parse(reply)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            return None
        candidate = tree.body[0]
        if (
            candidate.name != name
            or candidate.decorator_list
            or getattr(candidate, "type_params", ())
        ):
            return None
        original = base.definitions[name]
        # Annotations and module imports stay with the owner. Do not silently
        # reinterpret defaults, keyword-only names, import aliases, or star imports.
        expected = deepcopy(original.args)
        for sig in (candidate.args, expected):
            for arg in ast.walk(sig):
                if isinstance(arg, ast.arg):
                    arg.annotation = None
        if ast.dump(candidate.args) != ast.dump(expected):
            return None
        for n in ast.walk(candidate):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    key = a.asname or a.name.split(".")[0]
                    if (
                        key == "*"
                        or key in base.definitions
                        or (key in base.imports and base.imports[key] != ast.dump(n))
                    ):
                        return None
        donor = _parse("", source)
        new = donor.definitions[name]
        if ast.dump(ast.Module(body=new.body, type_ignores=[])) == ast.dump(
            ast.Module(body=candidate.body, type_ignores=[])
        ):
            return None
        new.body = candidate.body
        donor.lines[name] = ast.unparse(new)
        return _join(base, donor, (name,))
    except (ValueError, TypeError, SyntaxError, KeyError, RecursionError):
        return None


def paired_input(source, laws, *, expressions=True):
    """Offer f(x,x) in place of f(x,None) for an ignored second result.
    Only for matrix pair functions. Not an equivalence; check the entire result.
    """
    names = {law.names[0] for law in laws if law.kind == "transform_batch"}
    if not names or len(source.encode()) > 16000:
        return None
    try:
        tree = ast.parse(source)
        known = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        changed = False
        taken = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        taken.update(n.arg for n in ast.walk(tree) if isinstance(n, ast.arg))
        for n in ast.walk(tree):
            if not isinstance(n, ast.Assign) or len(n.targets) != 1:
                continue
            lhs = n.targets[0]
            rhs = n.value
            if (
                isinstance(lhs, ast.Tuple)
                and len(lhs.elts) == 2
                and isinstance(lhs.elts[1], ast.Name)
                and lhs.elts[1].id == "_"
                and isinstance(rhs, ast.Call)
                and isinstance(rhs.func, ast.Name)
                and rhs.func.id in names & known
                and len(rhs.args) == 2
                and not rhs.keywords
                and isinstance(rhs.args[1], ast.Constant)
                and rhs.args[1].value is None
                and (isinstance(rhs.args[0], ast.Name) or expressions)
            ):
                if isinstance(rhs.args[0], ast.Name):
                    rhs.args[1] = deepcopy(rhs.args[0])
                else:
                    # Evaluate a nontrivial expression exactly once, in argument order.
                    fresh = "_probe_arg"
                    while fresh in taken:
                        fresh += "_"
                    taken.add(fresh)
                    rhs.args = [
                        ast.NamedExpr(ast.Name(fresh, ast.Store()), rhs.args[0]),
                        ast.Name(fresh, ast.Load()),
                    ]
                changed = True
        if changed:
            return ast.unparse(tree)
    except (ValueError, SyntaxError, RecursionError, TypeError):
        return None
    return None


def materialize_once(source, task):
    """Offer one bounded repair for repeated membership scans of a one-shot iterable."""
    if len(source.encode()) > 16000 or not re.search(
        r"single[- ]pass|one[- ]pass|one[- ]shot", task, re.IGNORECASE
    ):
        return None
    try:
        tree = ast.parse(source)
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef) or fn.decorator_list:
                continue
            for arg in fn.args.args + fn.args.posonlyargs:
                if not re.search(
                    r"\b"
                    + re.escape(arg.arg)
                    + r"\b[^.\n]{0,80}(?:single[- ]pass|one[- ]pass|one[- ]shot)",
                    task,
                    re.IGNORECASE,
                ):
                    continue
                uses = [
                    n
                    for n in ast.walk(fn)
                    if isinstance(n, ast.Name) and n.id == arg.arg
                ]
                if len(uses) != 1:
                    continue
                for loop in ast.walk(fn):
                    if not isinstance(
                        loop,
                        (
                            ast.For,
                            ast.ListComp,
                            ast.SetComp,
                            ast.DictComp,
                            ast.GeneratorExp,
                        ),
                    ):
                        continue
                    if not any(
                        isinstance(c, ast.Compare)
                        and len(c.ops) == 1
                        and isinstance(c.ops[0], (ast.In, ast.NotIn))
                        and c.comparators[0] is uses[0]
                        for c in ast.walk(loop)
                    ):
                        continue
                    at = 1 if ast.get_docstring(fn) is not None else 0
                    fn.body.insert(
                        at, ast.parse(f"{arg.arg} = tuple({arg.arg})").body[0]
                    )
                    return ast.unparse(tree) + "\n"
    except (SyntaxError, ValueError, RecursionError, TypeError):
        return None


@dataclass(frozen=True)
class Evidence:
    candidate: Candidate
    # Host check IDs. A diagnostic is never sufficient to mark a unit as verified.
    passed: frozenset[str] = frozenset()
    failed: frozenset[str] = frozenset()


class Allocation:
    """One edit, adaptive waves. Price every attempted generation, keep one final call."""

    def __init__(self, budget, width, depth):
        if min(budget, width, depth) < 1:
            raise ValueError("invalid limits")
        self.left, self.width, self.depth = budget, width, depth
        self.events = []
        self.level = {"main": 0}
        self.previewed = {}
        self.attempts = Counter()
        self.stalls = 0
        self.used = False

    async def solve(
        self,
        initial,
        units,
        dispatch,
        verify,
        capacity,
        current=lambda: True,
        *,
        proof=False,
        seed=None,
        options=None,
        task="",
        experiment=None,
        adaptive=False,
        coordinated=False,
        concurrent=False,
        preferences=None,
        witnesses=None,
        integrate=None,
        admit_wave=None,
    ):
        if self.used or not units or len({u.name for u in units}) != len(units):
            raise ValueError("one fresh, nonempty partition required")
        self.used = True
        best = initial
        self.previewed[fingerprint(best.candidate.source)] = best
        base = seed or best.candidate.source
        parts = {}
        negative = {}
        from .inquiry import Focus, Inquiry, interfaces, isolate
        from .probes import compile_laws

        laws = compile_laws(task) if not proof else ()
        inquiry = Inquiry(laws, experiment, self.events)
        if witnesses is not None:
            inquiry.memory = witnesses
        from .collective import Collective

        control = Collective(units, self.events, preferences) if coordinated else None
        from .partitions import pipeline

        flow = pipeline(task, laws, units) if control and not proof else None
        guidance = None
        proof_trials = 2

        repairs_left = 2
        repeats = 0
        collapsed = False
        if not proof:
            from src.coding.swarm_search import collapsed_python

            collapsed = collapsed_python(best.candidate.source)
            try:
                module = _parse("", base)
                if module:
                    parts.update(module.lines)
            except (TypeError, ValueError, SyntaxError, RecursionError):
                pass
        parent = "main"
        self.events.append(
            {
                "kind": "partition",
                "units": [u.name for u in units],
                "dependencies": [list(u.needs) for u in units],
            }
        )

        async def check(text, actor):
            if not text.strip() or len(text.encode()) > 16000 or not current():
                return None
            key = fingerprint(text)
            if key not in self.previewed:
                value = await verify(actor, text)
                if value is None or not current():
                    return None
                if (
                    value.candidate.source != text
                    or value.passed & value.failed
                    or (value.candidate.passed and value.failed)
                ):
                    raise ValueError("invalid verification receipt")
                self.previewed[key] = value
            return self.previewed[key]

        def score(e):
            c = e.candidate
            return (
                c.passed,
                len(e.passed),
                c.checks,
                bool(c.source.strip()),
                -int("SyntaxError" in c.error),
            )

        while current() and self.left and not best.candidate.passed:
            c = best.candidate
            if integrate and integrate() and self.left:
                self.left = 1
                parent = "main"
                guidance = None
                self.events.append({"kind": "integration-reserve"})
            if (
                self.level[parent] >= self.depth
                or not capacity(parent)
                or self.left == 1
            ):
                parent = "main"
            available = min(self.width, capacity(parent), self.left)
            if available <= 0:
                break

            def hit(u, labels):
                return any(u.name in re.findall(r"\w+", s) for s in labels)

            def priority(u, best=best, c=c):
                return (
                    not hit(u, best.failed),
                    not hit(u, [c.error]),
                    self.attempts[u.name],
                    len(u.needs),
                )

            pending = [
                u for u in units if not hit(u, best.passed) or hit(u, best.failed)
            ]
            if proof:
                pending = [u for u in units if u.name not in parts] or list(units)
            if guidance:
                focus_names = set(guidance.targets)
                selected = [u for u in units if u.name in focus_names]
                pending = selected
            full = (
                self.left == 1
                or not pending
                or (
                    not guidance
                    and self.stalls >= 2
                    and (not proof or len(parts) == len(units))
                )
            )
            if proof and not parts and len(pending) > self.left - 1:
                full = True
            reset = bool(guidance and guidance.reset)
            if full:
                group = []
                jobs = [
                    Job(
                        "repair",
                        {
                            "draft": excerpt(c.source, 3600),
                            "failure": excerpt(c.error, 550),
                            "possible_issues": {"retain": sorted(best.passed)[:8]},
                        },
                        "low",
                        "Repair the complete solution. Preserve all working parts. Return the entire artifact.",
                    )
                ]
            else:
                size = min(available, self.left - 1, len(pending))
                if self.stalls and not proof and not guidance and not control:
                    size = 1
                # "A calls B" blames only the caller. A failed round trip
                # implicates both participants and must keep both eligible.
                callers = {
                    law.label: law.names[0] for law in laws if law.kind == "calls"
                }
                focus = [
                    u
                    for u in pending
                    if hit(
                        u, [callers.get(k, k) if control else k for k in best.failed]
                    )
                ]
                if focus and not proof and self.stalls == 0 and not guidance:
                    pending = focus
                group = sorted(pending, key=priority)
                if not control:
                    group = group[:size]
                jobs = []
                for u in group:
                    mode = (
                        "repair"
                        if self.attempts[u.name] or hit(u, best.failed)
                        else "implement"
                    )
                    context = {
                        "possible_issues": {
                            "unit": u.name,
                            "contract": u.signature,
                            "needs": list(u.needs),
                            "retain": sorted(best.passed)[:8],
                            "diagnostic": excerpt(c.error, 400),
                        }
                    }
                    if u.name in negative and negative[u.name][0] == fingerprint(base):
                        context["possible_issues"]["previous_regression"] = negative[
                            u.name
                        ][1]
                    if not proof:
                        if collapsed:
                            context["possible_issues"]["line_recovery"] = True
                        context.update(
                            target_function=u.name,
                            interfaces={x.name: x.signature for x in units},
                        )
                        instruction = f"Implement ONLY def {u.name}({u.signature}). Use local imports. Do not output peer functions."
                    else:
                        instruction = (
                            "Prove ONLY this conjunct as an isolated Lean tactic body. Do not split the original goal. Target: "
                            + u.signature
                        )
                    if not proof and u.needs:
                        context["possible_issues"]["dependency_checks"] = [
                            s
                            for s in sorted(best.passed)
                            if any(name in re.findall(r"\w+", s) for name in u.needs)
                        ][:4]
                    if mode == "repair":
                        context["draft"] = excerpt(parts.get(u.name, ""), 1200)
                    if control and not proof:
                        hints = []
                        for law in laws:
                            if law.names[0] != u.name:
                                continue
                            if law.kind == "calls":
                                hints.append(f"Call {law.names[1]} inside {u.name}.")
                            if law.kind == "transform_batch":
                                hints.append(
                                    "For column statistics fit only on training X (axis=0). Preserve the requested return shape. Each query row must be independent of other query rows."
                                )
                            if law.kind == "predict_batch":
                                hints.append(
                                    "Use the same feature space for training and test. Class indices map through the class list. Row indices map through y. Return original labels for classification."
                                )
                        if hints:
                            context["possible_issues"]["contract_hints"] = hints
                    jobs.append(
                        Job(
                            mode,
                            context,
                            "low" if self.attempts[u.name] == 0 else "medium",
                            instruction,
                        )
                    )
                    if not control:
                        self.attempts[u.name] += 1
            if full and repeats:
                # A failed identical draft is a poor conditioning signal.
                # Preserve the diagnostic and verified IDs but discard the anchor.
                jobs = [
                    Job(
                        "reason",
                        {
                            "failure": excerpt(c.error, 450),
                            "possible_issues": {
                                "retain": sorted(best.passed)[:8],
                                "stalled": repeats,
                            },
                        },
                        "low",
                        "Start again from the public contract. Derive a different complete solution, checking each interface and boundary input.",
                    )
                ]
            if guidance:
                for i, job in enumerate(jobs):
                    packet = job.context
                    packet.setdefault("possible_issues", {})["experiment"] = (
                        guidance.request
                    )
                    if guidance.reset:
                        packet.pop("draft", None)
                    jobs[i] = Job(
                        "reason" if guidance.reset else "repair",
                        packet,
                        "low",
                        job.instruction
                        + " Use the experiment. "
                        + (
                            "Derive independently."
                            if guidance.reset
                            else "Check this boundary first."
                        ),
                    )
                self.events.append(
                    {
                        "kind": "replan",
                        "mode": jobs[0].role,
                        "targets": [u.name for u in group],
                        "parent": parent,
                        "full": full,
                    }
                )
                guidance = None
            if control and group:
                plan = control.plan(group, jobs, self.left, reset, limit=size)
                work = control.prepare(group, jobs, plan, base, best.passed)
                if not work:
                    group = []
                    jobs = [
                        Job(
                            "reason",
                            {"failure": excerpt(c.error, 450)},
                            "low",
                            "Reconstruct the complete solution from the original contract.",
                        )
                    ]
                    full = True
                    parent = "main"
                else:
                    group, jobs = map(list, zip(*work, strict=True))
                    for u in group:
                        self.attempts[u.name] += 1
            if control and full:
                parent = "main"
                if jobs[0].role == "reason" and self.left > 2:
                    jobs = [
                        Job("reason", jobs[0].context, "medium", jobs[0].instruction)
                    ]
            # Give each worker a smaller problem. The coordinator restores
            # the public interface and verifies the assembled program below.
            stages = set()
            if flow and not full:
                for i, unit in enumerate(group):
                    if self.attempts[unit.name] > 2:
                        continue
                    stages.add(unit.name)
                    job = jobs[i]
                    jobs[i] = Job(
                        job.role,
                        {
                            "target_function": unit.name,
                            "stage_task": flow.request(unit.name),
                        },
                        job.effort,
                        "Implement the isolated pipeline stage in the request. The caller handles composition.",
                    )
                if stages:
                    self.events.append({"kind": "pipeline", "stages": sorted(stages)})
            parents = (
                control.routes(group, parent, self.level, self.depth, capacity, reset)
                if control
                else [parent] * len(jobs)
            )
            if control and any(parents.count(o) > capacity(o) for o in set(parents)):
                return None
            if admit_wave and not admit_wave(jobs):
                self.events.append({"kind": "return", "reason": "wave-cost"})
                break
            self.left -= len(jobs)
            self.events.append(
                {
                    "kind": "wave",
                    "parent": parent,
                    "depth": max(self.level[o] for o in parents) + 1,
                    "units": [x.name for x in group],
                    "roles": [j.role for j in jobs],
                    **(
                        {"parents": parents, "efforts": [j.effort for j in jobs]}
                        if control
                        else {}
                    ),
                    "left": self.left,
                }
            )
            if control:
                # A single aggregate admission precedes all parent-specific batches.
                batches = {}
                for i, owner in enumerate(parents):
                    batches.setdefault(owner, []).append(i)

                async def submit(owner, indices, batch=jobs):
                    if not current():
                        return None
                    try:
                        return await dispatch(owner, [batch[i] for i in indices])
                    except (TimeoutError, ConnectionError):
                        return [None] * len(indices)

                # Concurrent dispatch is enabled for the slot-limited live scheduler.
                tasks = {}
                if concurrent and len(batches) > 1:
                    try:
                        async with asyncio.TaskGroup() as pool:
                            for owner, indices in batches.items():
                                tasks[owner] = pool.create_task(submit(owner, indices))
                    except ExceptionGroup as errors:
                        if len(errors.exceptions) == 1:
                            raise errors.exceptions[0] from errors
                        raise
                replies = [None] * len(jobs)
                for owner, indices in batches.items():
                    rows = (
                        tasks[owner].result() if tasks else await submit(owner, indices)
                    )
                    if rows is None or not current():
                        return None
                    for i, row in zip(indices, rows, strict=True):
                        replies[i] = row
            else:
                replies = await dispatch(parent, jobs)
            if not current() or replies is None:
                return None
            if len(replies) != len(jobs):
                raise ValueError("missing slot")
            variants = []
            individual_edits = {}
            owners = {}
            for owner, row in zip(parents, replies, strict=True):
                if row:
                    if row[0] in self.level:
                        raise ValueError("reused actor")
                    self.level[row[0]] = self.level[owner] + 1
            if control and group:
                control.complete(group, jobs, replies, parents)
            origins = []
            assembled = base
            if full:
                if replies[0]:
                    variants.append((replies[0][1], replies[0][0]))
            else:
                for u, row in zip(group, replies, strict=True):
                    if not row or not row[1].strip():
                        continue
                    actor, text = row
                    owners[actor] = u.name
                    if proof:
                        parts[u.name] = text
                    else:
                        if collapsed_python(text):
                            collapsed = True
                        patch = normalize(text, u)
                        if u.name in stages:
                            patch = flow.adapt(u.name, patch)
                        merged = graft(assembled, patch, u.name)
                        if not merged:
                            self.events.append(
                                {
                                    "kind": "rejected_patch",
                                    "unit": u.name,
                                    "actor": actor,
                                }
                            )
                            continue
                        individual = graft(base, patch, u.name)
                        if individual:
                            variants.append((individual, actor))
                            individual_edits[u.name] = fingerprint(individual)
                        assembled = merged
                    origins.append(actor)
                if proof and origins and all(u.name in parts for u in units):
                    bodies = [parts[u.name] for u in units]
                    assembled = assemble(bodies)
                    if options:
                        variants.append((assembled, origins[-1]))
                        assembled = guarded_proof(bodies, options)
                if origins and (not proof or len(parts) == len(units)):
                    variants.insert(0, (assembled, origins[-1]))
                    self.events.append(
                        {
                            "kind": "assemble",
                            "actors": origins,
                            "digest": fingerprint(assembled),
                        }
                    )
            # A complete Lean check can identify a useful partial proof by
            # intervention. Never accept a fragment in isolation.
            interventions = {}
            if (
                adaptive
                and proof
                and options
                and not full
                and origins
                and proof_trials
                and len(parts) == len(units)
            ):
                for i, u in enumerate(units):
                    if not proof_trials:
                        continue
                    alt = assemble(
                        [
                            options[j] if j == i else parts[v.name]
                            for j, v in enumerate(units)
                        ]
                    )
                    if alt and fingerprint(alt) not in self.previewed:
                        interventions[fingerprint(alt)] = u.name
                        variants.append((alt, origins[-1]))
                        proof_trials -= 1
            old = best
            leader = None
            seen_wave = set()
            novel = False
            # Try one scope-limited adapter on previously unseen mismatches.
            # The same verifier must recheck the complete artifact.
            proposal = None
            if repairs_left and laws:
                for text, actor in variants[:1]:
                    proposal = paired_input(text, laws)
                    if proposal and fingerprint(proposal) not in self.previewed:
                        repairs_left -= 1
                        variants.append((proposal, actor))
                        self.events.append(
                            {
                                "kind": "adapter",
                                "actor": actor,
                                "digest": fingerprint(proposal),
                            }
                        )
            if adaptive and not proof and repairs_left and task:
                for text, actor in variants[:1]:
                    _, alias = interfaces(text, task)
                    if alias and fingerprint(alias) not in self.previewed:
                        repairs_left -= 1
                        variants.insert(0, (alias, actor))
                        self.events.append(
                            {"kind": "interface-repair", "digest": fingerprint(alias)}
                        )
            for text, actor in variants:
                digest = fingerprint(text)
                if digest in seen_wave:
                    continue
                seen_wave.add(digest)
                novel |= digest not in self.previewed
                if not current():
                    return None
                ev = await check(text, actor)
                if ev is None:
                    continue
                if digest in interventions:
                    self.events.append(
                        {
                            "kind": "intervention",
                            "replaced": interventions[digest],
                            "passed": ev.candidate.passed,
                            "digest": digest,
                        }
                    )
                delta = compatibility(old, ev)
                if ev.passed or old.passed or ev.failed:
                    self.events.append(
                        dict(
                            kind="compatibility",
                            actor=actor,
                            digest=fingerprint(text),
                            base=fingerprint(old.candidate.source),
                            **delta,
                        )
                    )
                if delta["lost"]:
                    # Do not attribute a joint regression to the last contributor.
                    if (
                        actor in owners
                        and text != proposal
                        and not proof
                        and (len(origins) == 1 or text != assembled)
                    ):
                        negative[owners[actor]] = fingerprint(base), delta["lost"][:3]
                    continue
                if ev.candidate.passed:
                    rejected = await inquiry.regressions(text, current)
                    if not current():
                        return None
                    if rejected is None or rejected:
                        self.events.append(
                            {
                                "kind": "withheld",
                                "digest": digest,
                                "failed": list(rejected or ()),
                            }
                        )
                        continue
                    if control and group and current():
                        control.observe(
                            group, jobs, old, individual_edits, self.previewed, proof
                        )
                    return ev.candidate if current() else None
                if (
                    best.passed <= ev.passed
                    and score(ev) >= score(best)
                    and (ev.passed != best.passed or leader is None)
                ):
                    best, leader = ev, actor
            if not current():
                return None
            if control and group:
                control.observe(
                    group, jobs, old, individual_edits, self.previewed, proof
                )
                while control.local_left and current():
                    proposed = await control.reuse(
                        best, check, graft, current, inquiry.regressions
                    )
                    if not current():
                        return None
                    if proposed is best:
                        break
                    if proposed.candidate.passed:
                        return proposed.candidate
                    best = proposed
                    leader = best.candidate.actor
            if leader:
                base = best.candidate.source
                if not proof:
                    try:
                        module = _parse("", base)
                        if module:
                            parts = module.lines.copy()
                    except (TypeError, ValueError, SyntaxError, RecursionError):
                        pass
                self.events.append(
                    {
                        "kind": "retain",
                        "actor": leader,
                        "checks": sorted(best.passed),
                        "digest": fingerprint(base),
                    }
                )
            repeats = 0 if novel else repeats + 1
            if repeats:
                self.events.append({"kind": "stalled", "count": repeats})
            self.stalls = 0 if score(best) > score(old) else self.stalls + 1
            parent = leader or next((r[0] for r in replies if r), "main")
            if control and control.misses and self.left > 1:
                guidance = Focus(
                    tuple(sorted(control.misses)),
                    "Retry only the missing output. Preserve checked dependencies.",
                    False,
                )
                parent = "main"
            elif adaptive and self.left and current():
                observations = list(self.previewed.values())
                if proof and len(parts) == len(units) and self.stalls:
                    # For repeated rejected assemblies, minimize perturbation.
                    target = min(units, key=lambda u: self.attempts[u.name])
                    guidance = Focus(
                        (target.name,),
                        "The full proof failed. Re-derive just this obligation, leaving peers fixed.",
                        True,
                    )
                elif not proof:
                    if not full and len(individual_edits) > 1:
                        singles = {
                            k: self.previewed[v]
                            for k, v in individual_edits.items()
                            if v in self.previewed
                        }
                        guidance = isolate(
                            old, self.previewed.get(fingerprint(assembled)), singles
                        )
                        if guidance:
                            self.events.append(
                                {
                                    "kind": "isolate",
                                    "targets": list(guidance.targets),
                                    "controls": individual_edits,
                                    "joint": fingerprint(assembled),
                                }
                            )
                    if not guidance and laws:
                        guidance = await inquiry.decide(best, observations, current)
                        if not current():
                            return None
                        peer = self.previewed.get(inquiry.preferred)
                        if (
                            peer
                            and not peer.candidate.passed
                            and best.passed <= peer.passed
                        ):
                            # A new witness may break a tie. Never promote a
                            # withheld public success or revive an old regression.
                            candidate = peer.candidate.source
                            if (
                                await inquiry.regressions(candidate, current) == ()
                                and current()
                            ):
                                try:
                                    module = _parse("", candidate)
                                except (
                                    SyntaxError,
                                    ValueError,
                                    TypeError,
                                    RecursionError,
                                ):
                                    module = None
                                if (
                                    module
                                    and {u.name for u in units}
                                    <= module.definitions.keys()
                                ):
                                    best, base, parts = (
                                        peer,
                                        candidate,
                                        module.lines.copy(),
                                    )
                                    self.events.append(
                                        {"kind": "switch", "digest": inquiry.preferred}
                                    )
                                    guidance = Focus(
                                        (),
                                        "Keep the version that passes the distinguishing input. Resolve remaining checks.",
                                        False,
                                    )
                                    self.stalls = repeats = 0
                if (
                    guidance is None
                    and (repeats or self.stalls >= 2)
                    and (not proof or len(parts) == len(units))
                ):
                    guidance = Focus(
                        (),
                        "No new verified progress. Derive the entire artifact independently using the public examples.",
                        True,
                    )
                if guidance and guidance.reset:
                    parent = "main"
        return best.candidate if best.candidate.passed and current() else None


async def run_contracts(search, source):
    """Return (handled, result). An unrecognized structure keeps the original search."""
    if search.expected or not search.failed or not search.current():
        return False, None
    proof = search.proof_block or bool(search.proof_prefix)
    prefix = search.proof_prefix or ""
    seed = None
    if proof:
        parts = goals(prefix or search.task)
        if not parts:
            return False, None
        units = [Unit(f"part{i + 1}", p) for i, p in enumerate(parts)]
        forward = forward_proof(prefix or search.task, search.declarations)
        if forward and search.current():
            await search.evaluate("forward", prefix + forward)
            search.record(
                "contract-local", strategy="forward", passed=bool(search.passing)
            )
            if search.passing:
                return True, search.passing[0]
        await search.evaluate(
            "conjuncts", prefix + local_proof(parts, search.declarations)
        )
        search.record("contract-local", count=len(parts), passed=bool(search.passing))
        if search.passing:
            return True, search.passing[0]
        if search.current():
            alternative = alternate_proof(prefix or search.task, search.declarations)
            if alternative:
                await search.evaluate("conjunct-recovery", prefix + alternative)
                search.record(
                    "contract-local", strategy="rewrite", passed=bool(search.passing)
                )
                if search.passing:
                    return True, search.passing[0]
    elif search.path.endswith(".py"):
        from .inquiry import interfaces

        _, alias = interfaces(source, search.task)
        if alias and search.current():
            await search.evaluate("interface-repair", alias)
            search.record(
                "contract-local", strategy="interface", passed=bool(search.passing)
            )
            if search.passing:
                return True, search.passing[0]
            if alias in search.contract_checks:
                before = search.contract_checks.get(source, (set(), set()))[0]
                if before <= search.contract_checks[alias][0]:
                    source = alias
        from .obligations import add_guards, paired_transform
        from .probes import compile_laws

        laws = compile_laws(search.task)
        before, failed = search.contract_checks.get(source, (set(), set()))
        proposal = add_guards(source, laws, failed)
        if proposal and search.current():
            await search.evaluate("range-guards", proposal)
            search.record(
                "contract-local", strategy="bounds", passed=bool(search.passing)
            )
            if search.passing:
                return True, search.passing[0]
            after = search.contract_checks.get(proposal, (set(), set()))[0]
            if before < after:
                source = proposal
        before, failed = search.contract_checks.get(source, (set(), set()))
        for candidate in paired_transform(source, laws, failed, task=search.task):
            if not search.current():
                return True, None
            await search.evaluate("paired-transform", candidate)
            search.record(
                "contract-local", strategy="transform", passed=bool(search.passing)
            )
            if search.passing:
                return True, search.passing[0]
            after = search.contract_checks.get(candidate, (set(), set()))[0]
            if before < after:
                source, before = candidate, after
        parsed = discover(source, search.task)
        if not parsed:
            return False, None
        seed, units = parsed
        # The missing call isn't in the draft's AST yet. Preserve the
        # required callee's interface in the caller's isolated context.
        names = {u.name for u in units}
        for law in laws:
            if law.kind == "calls" and set(law.names) <= names:
                caller, callee = law.names
                units = [
                    Unit(u.name, u.signature, tuple(sorted({*u.needs, callee})))
                    if u.name == caller
                    else u
                    for u in units
                ]
        adapter = paired_input(source, laws)
        if adapter and search.current():
            await search.evaluate("paired-input", adapter)
            search.record(
                "contract-local", strategy="paired-input", passed=bool(search.passing)
            )
            if search.passing:
                return True, search.passing[0]
        alternative = materialize_once(source, search.task)
        if alternative:
            await search.evaluate("materialize-once", alternative)
            search.record(
                "contract-local", strategy="materialize", passed=bool(search.passing)
            )
            if search.passing:
                return True, search.passing[0]
    else:
        return False, None
    router = getattr(search, 'router', None)
    if router and not router.components():
        return False, None
    budget = search.capacity()
    if not budget:
        return True, None
    cfg = search.o.config
    policy = Allocation(
        budget, int(cfg.get("max_branches", 3)), int(cfg.get("max_depth", 3))
    )

    def evidence(actor, text):
        passed, failed = search.contract_checks.get(text, (set(), set()))
        error = " ".join(
            msg for _, draft, msg in reversed(search.failed) if text == draft
        )[:950]
        if proof:
            from .probes import countermodel

            hint = countermodel(prefix or search.task)
            if hint:
                error = hint + " " + error
        return Evidence(
            Candidate(
                actor,
                text.removeprefix(prefix),
                text in search.passing,
                error,
                len(passed),
            ),
            frozenset(passed),
            frozenset(failed),
        )

    async def verify(actor, text):
        await search.evaluate(actor, prefix + text)
        if prefix + text not in search.contract_checks:
            return None
        return evidence(actor, prefix + text)

    async def dispatch(parent, jobs):
        rows = await search.wave(
            [(j.role, j.instruction, j.context) for j in jobs],
            parent,
            profiles=[j.effort for j in jobs],
        )
        if rows is None or len(rows) != len(jobs) or not search.current():
            return None
        return [(r["id"], r["result"].content) if r else None for r in rows]

    async def experiment(text, plans):
        from .probes import probe

        run_probe = getattr(search, "probe_candidate", probe)
        return await search.o.control.call(lambda: run_probe(text, plans))

    from .collective import Preferences

    memory = getattr(search.o.harness, "swarm_graph", None)
    path = memory.path.with_name("swarm-preferences.json") if memory else None
    scope = fingerprint(
        [
            1,
            search.path,
            search.task,
            [(k, search.o.ws.checks[k]) for k in sorted(search.checks)],
            sorted((k, v.hex()) for k, v in search.snapshot().items()),
        ]
    )
    preferences = Preferences(path, scope)
    recovery = getattr(router, "recovery", None)
    if router:
        start = search.o.policy.budget.spent
        if recovery:
            recovery.start("components", router.category)
    result = await policy.solve(
        evidence("main", source),
        units,
        dispatch,
        verify,
        search.capacity,
        search.current,
        proof=proof,
        seed=seed,
        options=proof_options(parts, search.declarations) if proof else None,
        task=search.task,
        adaptive=True,
        coordinated=True,
        concurrent=True,
        preferences=preferences,
        admit_wave=recovery.component_wave if recovery else None,
        witnesses=search.extra_laws
        if getattr(search, "contract", None) and search.contract[0] == search.path
        else None,
        experiment=experiment,
        integrate=lambda: search.integration_due() if hasattr(search, "integration_due") else False,
    )
    for event in policy.events:
        search.record(
            "contract-" + event["kind"],
            **{k: v for k, v in event.items() if k != "kind"},
        )
    selected = prefix + result.source if result and search.current() else None
    if recovery and search.current():
        checked = selected is not None and selected in search.passing
        recovery.finish([Candidate("components", selected or "", checked)
                         if search.o.policy.budget.spent > start else None])
    elif router and search.current() and search.o.policy.budget.spent > start:
        router.observe('components', start, [selected] if selected and selected in search.passing else [])
    return True, selected
