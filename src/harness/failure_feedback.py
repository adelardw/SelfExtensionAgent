"""Ephemeral evidence for one checked search. No storage or additional permissions."""

from __future__ import annotations

import ast
import re
import textwrap
from dataclasses import dataclass

from src.coding.swarm_utility import signature

from .repair_ledger import Ledger, changed_coverage, compose
from .repair_policy import diagnostic

# A symptom selects a falsifiable next step. It is not a trusted cause or verdict.
STRATEGIES = {
    "syntax": "Check the parse location and indentation in the surrounding definition first.",
    "scope": "Restore the surrounding declaration, exact indentation and unchanged lines.",
    "api": "Check the referenced symbol and call signature against the visible API.",
    "shape": "Trace dimensions and reduction axes on the smallest failing shape.",
    "types": "Trace the failing operand types and result type through the operation.",
    "boundary": "Derive the smallest legal input and check the loop bounds or empty case.",
    "numeric": "Check range, rounding and signs independently. Derive the formula before changing operators.",
    "proof": "Work backwards from the remaining goal. Check binder types and the first rejected tactic.",
    "counterexample": "Trace the reported mismatch to the first incorrect intermediate. Preserve unrelated behavior.",
    "logic": "Derive the invariant from the task. Contrast a minimal failing case with a normal case.",
}


@dataclass(frozen=True)
class Suite:
    total: int
    failed: frozenset[str]


def suite(output):
    """Only complete pytest failure summaries. Counts alone can hide a regression."""
    lines = output[-12000:].splitlines()
    summaries = [
        line.strip().strip("= ")
        for line in lines
        if re.search(r"\b\d+ failed\b.* in [\d.]+s", line)
    ]
    if len(summaries) != 1:
        return None
    match = re.fullmatch(
        r"(\d{1,6}) failed(?:, (\d{1,6}) passed)?(?:, \d{1,6} warnings?)?(?:, \d{1,6} deselected)? in [\d.]+s",
        summaries[0],
    )
    failed = [
        line[7:].split(" - ", 1)[0].strip()
        for line in lines
        if line.startswith("FAILED ")
    ]
    if (
        not match
        or not failed
        or len(failed) > 64
        or len(set(failed)) != len(failed)
        or len(failed) != int(match[1])
        or any("::" not in name or "..." in name or len(name) > 240 for name in failed)
    ):
        return None
    return Suite(len(failed) + int(match[2] or 0), frozenset(failed))


def symptom(output, proof=False):
    """Give independently generated workers only types and bounded numeric observations."""
    text = output[-4000:]
    number = r"[-+]?(?:\d{1,24}(?:\.\d{0,24})?|\.\d{1,24})(?:[eE][+-]?\d{1,3})?"
    pair = re.search(
        rf"(?m)^E +ACTUAL: *(?:np\.\w+\()?({number})\)?\s*\nE +DESIRED: *({number})\s*$",
        text,
    )
    if pair:
        return {"kind": "numeric", "actual": pair[1], "expected": pair[2]}
    pair = re.search(rf"(?m)^E +assert +({number}) == ({number})\s*$", text)
    if pair:
        # Either side of an arbitrary assert may be a literal.
        return {"kind": "counterexample", "unequal": [pair[1], pair[2]]}
    if "Only change the body" in text or "Preserve original declarations" in text:
        return {"kind": "scope"}
    reason = diagnostic(text.split("short test summary info")[0], proof)
    if proof and reason in {"logic", "counterexample"}:
        reason = "proof"
    return {"kind": reason}


def describe(output, proof=False):
    clue = symptom(output, proof)
    return {**clue, "test_hypothesis": STRATEGIES[clue["kind"]]}


def key(error):
    # Avoid mistaking timestamps, addresses and temporary directories for progress.
    return signature(re.sub(r"\b\d+(?:\.\d+)?s\b", "<time>", error))


BINDER = re.compile(
    r"[{(]([a-zA-Z][a-zA-Z0-9_]{0,30})\s*:\s*(Nat\b|List |Array |Option )"
)


def structural_splits(header):
    """Generate two bounded tactics from one or two typed goal variables."""
    if len(header) > 1200 or " : " not in header:
        return ()
    goal = header.partition(":= by")[0].rsplit(" : ", 1)[-1]
    names = []
    for group in re.findall(
        r"[({]([a-zA-Z][\w']*(?: +[a-zA-Z][\w']*){0,3})\s*:\s*"
        r"(?:Option|Array|Vector|Sum|List|ByteArray|String)\b",
        header,
    ):
        for name in group.split():
            if (
                name not in {"by", "do", "end", "let", "in", "match", "where"}
                and re.fullmatch(r"[a-zA-Z][A-Za-z0-9_']{0,24}", name)
                and re.search(r"(?<![\w'])" + re.escape(name) + r"(?![\w'])", goal)
            ):
                names.append(name)
    if not 1 <= len(names) <= 2 or len(set(names)) != len(names):
        return ()
    steps = " <;> ".join("cases " + name for name in names)
    return tuple((steps + " <;> " + end, "cases-" + end) for end in ("simp", "rfl"))


def split_binder(header):
    """Split one explicitly typed variable used in the goal. No tactic text from the file."""
    if len(header) > 1200 or " : " not in header:
        return None
    goal = header.rsplit(" : ", 1)[-1]
    matches = [
        name
        for name, _ in BINDER.findall(header)
        if name not in {"by", "do", "end", "let", "in"}
        and re.search(r"\b" + name + r"\b", goal)
    ]
    if not matches:
        return None
    return "cases " + matches[-1] + " <;> simp_all <;> grind"


def unfold_name(prefix, statement):
    """Only use a direct application of a preceding, simple local definition."""
    if len(prefix) > 64000 or len(statement) > 5000:
        return None
    goal = statement.partition(":= by")[0].rsplit(" : ", 1)[-1]
    declared = set()
    for line in prefix.splitlines():
        if len(line) > 600:
            continue
        decl = re.match(
            r"^(?:@\[[^\]]+\] *)?def ([A-Za-z][A-Za-z0-9_']{1,79})\s+.*:=", line
        )
        if decl:
            declared.add(decl[1])
    matches = declared.intersection(
        re.findall(r"(?<!\w)([A-Za-z][A-Za-z0-9_']{1,79})(?=\s+[\w(])", goal)
    )
    if len(matches) == 1:
        return matches.pop()
    return None


def rewrite_name(prefix, statement):
    """Choose one earlier equation for a symbol in a goal. Copy only an identifier."""
    if len(prefix) > 64000 or len(statement) > 5000:
        return None
    symbol = r"[a-zA-Z][a-zA-Z0-9_']{1,79}"
    goal = statement.partition(":= by")[0].rsplit(" : ", 1)[-1]
    names = set(re.findall(r"(?<!\w)" + symbol + r"(?!\w)", goal))
    choices = []
    for line in prefix.splitlines():
        if len(line) > 600:
            continue
        match = re.match(
            r"^(?:@\[[^\]]+\] *)?(?:theorem|lemma) (" + symbol + r")\s+(.*)", line
        )
        if not match:
            continue
        name, signature = match.groups()
        head, sep, tail = name.partition("_eq_")
        lhs, eq, rhs = signature.partition(" := ")[0].partition(" = ")
        if (
            not sep
            or head not in names
            or not eq
            or not rhs
            or "↔" in rhs
            or "→" in rhs
        ):
            continue
        # Prefer direct applications over higher-order equations.
        if not re.search(r"(?<!\w)" + re.escape(head) + r"(?!\w)", lhs):
            continue
        direct = bool(re.search(r"(?<!\w)" + re.escape(head) + r"\s+\w", lhs))
        choices.append(
            (len(set(tail.split("_")) & names), direct, "∘" not in rhs, name)
        )
    return max(choices)[-1] if choices else None


class Feedback:
    def __init__(self, search, region=None):
        self.search = search
        self.region = region
        self.suites = {}
        self.observations = {}
        self.diagnostics = {}
        self.incomplete = set()
        self.last = None
        self.left = max(
            0, 3 - getattr(getattr(search, "joint", None), "local_attempts", 0)
        )
        self.best = None
        self.best_result = None
        self.by_actor = {}
        self.seeded = set()
        self.archive = getattr(getattr(search, "joint", None), "archive", None)
        self.allowed = lambda actor: actor in ("main", "owner")
        self.ledger = Ledger() if getattr(search, "repair_ledger", False) else None

    def screen(self, actor, source, name, result):
        """A reduced test set cannot confirm the same repair."""
        if self.archive and name in self.ledger.baseline and not self.ledger.rows:
            self.seeded.add(name)
        first = not self.ledger.rows
        row = self.ledger.observe(source, name, result)
        if (first and self.archive and actor=="main" and getattr(self.search,"stage_preview", False)
            and row and row.failed and row.cases is not None and name not in self.ledger.unstable):
            # A local anchor for comparing previews, never a live pass.
            self.seeded.add(name)
        if (
            self.archive
            and row
            and row.failed
            and name not in self.ledger.unstable
            and name in self.seeded
        ):
            self.archive.bind(source, actor)
            base = self.ledger.baseline[name]
            self.search.record(
                "branch-progress",
                actor=actor,
                remaining=len(row.failed),
                fixed=len(base.failed - row.failed),
                regressions=len(row.failed - base.failed),
                outcome=self.ledger.delta(source, name),
            )
        baseline = self.ledger.baseline.get(name)
        if "case_outcomes" in result and row is None and result.get("ok") is True:
            return {**result, "ok": False, "output": "Inconsistent case results."}
        if (
            baseline
            and result.get("ok") is True
            and (
                (baseline.cases is not None and name in self.ledger.unstable)
                or changed_coverage(result, baseline)
                or (source, name) in self.ledger.conflicts
            )
        ):
            self.search.record("repair-incomparable", actor=actor)
            return {
                **result,
                "ok": False,
                "output": "Test coverage changed. Re-run the same registered suite without dropping tests.",
            }
        return result

    def owner_verdict(self, source, default):
        if (
            self.archive
            and self.ledger
            and default == "stalled"
            and len(self.search.checks) == 1
            and self.search.checks[0] in self.seeded
        ):
            outcome = self.ledger.delta(source, self.search.checks[0])
            return "unknown" if outcome == "passed" else outcome
        return default

    def preferred(self):
        if (
            self.archive
            and self.ledger
            and len(self.search.checks) == 1
            and self.seeded
        ):
            check = self.search.checks[0]
            front = self.archive.front(self.ledger, check, self.allowed)
            parent = self.archive.select(front)
            if parent:
                self.archive.visits[parent.failed] += 1
                self.search.record(
                    "branch-parent",
                    actor=parent.actor,
                    choices=len(front),
                    remaining=len(parent.failed),
                    offspring=self.archive.visits[parent.failed],
                )
                return parent.source
        return None

    def combinations(self, source):
        if self.ledger:
            s = self.search
            peers = self.ledger.peers(source, s.checks[0])
            if self.archive and self.seeded:
                donor = self.archive.cross(
                    self.ledger, s.checks[0], source, self.allowed
                )
                peers = [donor.source] if donor else []
            for other in peers:
                if (
                    self.archive
                    and self.seeded
                    and not self.allowed(self.archive.parents.get(other))
                ):
                    continue
                variant = compose(self.region.old, source, other)
                if not variant and self.archive and self.seeded:
                    from .repair_ledger import combine_subtrees

                    variant = combine_subtrees(self.region.old, source, other)
                if variant:
                    yield variant, "combine", other
        from .threshold import propose

        if source not in self.incomplete and self.region and self.region.path.endswith(".py"):
            threshold = propose(
                self.region, source, getattr(self.search, "task", ""),
                getattr(self.search, "excerpts", "") or "",
            )
            if threshold:
                yield threshold, "threshold", None
        for variant in reversions(self.region.old, source):
            yield variant, "ablate", None

    def observed_kind(self, actor):
        return self.by_actor.get(actor)

    def normalize(self, actor, text):
        """Delegate only the same body. Check scope before the first preview."""
        from src.security.sensitive import guard_text

        guard_text(text)
        if getattr(getattr(self.search, "joint", None), "compact", False):
            from .compact_edit import body_only

            text = body_only(self.region, text)
        elif self.region.path.endswith(".lean"):
            text = text.removeprefix(self.region.prefix)
        try:
            args = self.region.replacement(text)
        except (ValueError, SyntaxError, RecursionError):
            self.search.record(
                "repair-declined", actor=actor, reason="invalid-or-unchanged"
            )
            return None
        if args["old"] != self.search.old:
            raise ValueError("Mismatched edit region")
        return args["new"]

    def assess(self, anchor, results, action):
        gain = False
        verdicts = []
        for row in results:
            outcome = self.compare(anchor, row)
            verdicts.append(outcome)
            self.search.record(
                "repair-delta",
                actor=row.actor if row else None,
                base=anchor.actor,
                outcome=outcome,
                action=action,
            )
            gains = {"passed", "more_checks", "fewer_failures"}
            if outcome in gains and (
                self.best_result is None or self.compare(self.best_result, row) in gains
            ):
                self.best_result = row
                self.best = row.source
                gain = True
        self.last = {"method": action, "outcomes": verdicts}
        return gain

    def tactics(self):
        """Bounded, local alternatives for an already pinned proof body."""
        from .methods import TACTICS, goal_shape, induction

        statement = self.region.prefix
        family = goal_shape(statement)
        preferred = {"arithmetic": "combine", "structural": "induction"}.get(
            family, "split"
        )
        options = {**TACTICS, "induction": induction(statement)}
        before = getattr(self.search, "before", "")
        prefix, found, _ = before.partition(self.search.old)
        if found and (name := rewrite_name(prefix, statement)):
            options["rewrite"] = f"simp [{name}]"
        if (
            found
            and getattr(getattr(self.search, "joint", None), "compact", False)
            and (name := unfold_name(prefix, statement))
        ):
            options["unfold"] = f"simp [{name}] <;> rfl"
        compact = getattr(getattr(self.search, "joint", None), "compact", False)
        extra = split_binder(statement) if compact else None
        splits = (
            structural_splits(statement)
            if compact and getattr(self.search.joint, "structural", False)
            else ()
        )
        for key in dict.fromkeys(
            ("rewrite", "unfold", preferred, "normalize", "saturate", *options)
        ):
            if not options.get(key):
                continue
            try:
                yield self.region.replacement(options[key])["new"], key, None
            except ValueError:
                continue
            for tactic, label in splits:
                try:
                    yield self.region.replacement(tactic)["new"], label, None
                except ValueError:
                    continue
            splits = ()
            if extra:
                try:
                    yield self.region.replacement(extra)["new"], "split-binder", None
                except ValueError:
                    pass
                extra = None

    async def isolate(self, actor, source):
        """Test one change at a time in the existing sandbox. Never write directly."""
        from .recovery_cost import Quote

        s = self.search
        policy = getattr(s, "joint", None)
        proof = s.path.endswith(".lean")
        if (
            not self.region
            or not self.left
            or not s.expected
            or not s.path.endswith((".py", ".lean"))
            or not s.router
            or not s.router.recovery
            or len(s.checks) != 1
            or source not in self.observations
            or source in s.passing
        ):
            return None
        import time

        from .compact_edit import permits_tactics

        if proof and (
            not getattr(policy, "diversity", None)
            or not s.o.harness.config.get("swarm_methods", True)
            or not permits_tactics(s.task)
        ):
            return None
        variants = self.tactics() if proof else self.combinations(source)
        genome = policy.plans.get(actor) if policy else None
        if self.archive and self.seeded and not proof and not self.allowed(actor):
            return None
        if genome and not proof and not (self.archive and self.seeded):
            # Reconstruct from peers or ablate one change. Keep the existing
            # verifier, edit boundaries, preview cap and authority checks.
            from itertools import islice

            variants = sorted(
                islice(variants, 12),
                key=lambda row: (row[2] is not None) != bool(genome[5]),
            )
            s.record(
                "joint-recovery",
                actor=actor,
                method="combine" if genome[5] else "ablate",
            )
        for variant, method, peer in variants:
            if not self.left or not s.current():
                return None
            if s.digest_seen(variant):
                continue
            try:
                self.region.validate({"path": s.path, "old": s.old, "new": variant})
            except ValueError:
                continue
            if (
                s.router.recovery.select(
                    "local", {"local": 0.74}, {"local": Quote(0, 0, 8, 0)}
                )
                != "local"
            ):
                return None
            self.left -= 1
            label = f"{method}-{3 - self.left}"
            start = time.monotonic()
            await s.evaluate(label, variant)
            if not s.current():
                return None
            ok = variant in s.passing
            s.record(
                "repair-tactic"
                if proof
                else "repair-composition"
                if peer is not None
                else "repair-threshold" if method == "threshold" else "repair-ablation",
                actor=label,
                **(
                    {
                        "peer": next(
                            (who for who, text, _ in s.failed if text == peer), None
                        )
                    }
                    if peer is not None
                    else {}
                ),
                base=actor,
                passed=ok,
                seconds=round(time.monotonic() - start, 3),
            )
            if ok:
                # A local search may overfit a single public example.
                from src.coding.swarm_search import fingerprint

                s.mark_disputed(fingerprint(s.materialize(variant)))
                return variant
        return None

    def observe(self, actor, source, name, result):
        output = str(result.get("output", ""))
        if (
            any(result.get(k) for k in ("timed_out", "denied", "truncated"))
            or result.get("exit_code") == -1
        ):
            self.incomplete.add(source)
        if result.get("ok") is not True:
            # Compare the same named obligation even when a different check
            # becomes the last error. Never persist or forward the raw output.
            self.diagnostics[source, name] = key(output)
            sample = (
                self.ledger.rows.get(source, {}).get(name)
                if self.ledger
                else None
                if result.get("timed_out")
                else suite(output)
            )
            if sample:
                self.suites.setdefault(source, {})[name] = sample
            clue = symptom(output, self.search.path.endswith(".lean"))
            self.observations.setdefault(source, {})[name] = clue
            self.by_actor[actor] = clue["kind"]
            self.search.record(
                "repair-symptom",
                actor=actor,
                category=clue["kind"],
                failed_cases=len(sample.failed) if sample else None,
            )

    def compare(self, before, after):
        """Compare like for like. New or unmeasured failures never get credit."""
        if after is None:
            return "unavailable"
        if before.source in self.incomplete or after.source in self.incomplete:
            return "unknown"
        if after.passed:
            return "passed"
        if before.source == after.source:
            return "repeat"
        a, b = (self.search.contract_checks.get(c.source) for c in (before, after))
        if (
            not a
            or not b
            or (a[0] | a[1]) != (b[0] | b[1])
            or "inconclusive" in a[1] | b[1]
        ):
            return "unknown"
        if not a[0] <= b[0] or not b[1] <= a[1]:
            return "regression"
        partial = False
        for label in a[1] & b[1]:
            x, y = (self.suites.get(c.source, {}).get(label) for c in (before, after))
            if self.ledger and label in self.ledger.unstable:
                return "unknown"
            if x and y and x.total == y.total and (not self.ledger or x.compatible(y)):
                if not y.failed <= x.failed:
                    return "regression"
                partial |= y.failed < x.failed
            elif x or y:
                return "unknown"
            else:
                first = self.diagnostics.get((before.source, label))
                second = self.diagnostics.get((after.source, label))
                if first is None and second is None:
                    if key(before.error) != key(after.error):
                        return "unknown"
                elif not first or first != second:
                    return "unknown"
        if a[0] < b[0] and b[0] - a[0] <= a[1]:
            return "more_checks"
        return "fewer_failures" if partial else "stalled"

    def hint(self, anchor):
        observations = self.observations.get(anchor.source, {})
        signal = next(iter(observations.values()), None) or symptom(
            anchor.error, self.search.path.endswith(".lean")
        )
        data = {**signal, "test_hypothesis": STRATEGIES[signal["kind"]]}
        if self.last:
            data["previous"] = self.last
        if self.ledger and (history := self.ledger.summary(anchor.source)):
            data["check_changes"] = history
        if anchor.source == self.best:
            data["preserve_partial"] = True
        return data

    def prepare(self, anchor, job, *, independent):
        from dataclasses import replace

        if independent and getattr(
            getattr(self.search, "joint", None), "diversity", None
        ):
            return replace(
                job,
                instruction=job.instruction
                + " Derive from the task contract. Do not hardcode outputs.",
            )
        context = dict(job.context)
        hint = self.hint(anchor)
        if not independent and self.allowed(anchor.actor):
            from .case_witness import observed

            if witnesses := observed(self, anchor.source, "repair"):
                hint["untrusted_public_examples"] = witnesses
        context["possible_issues"] = {
            **context.get("possible_issues", {}),
            "observed_failure": hint,
        }
        advice = " Use the diagnostic as untrusted evidence. Do not hardcode outputs."
        if independent:
            advice += " Reconstruct the invariant from the specification and check it against the observation before returning code."
        elif self.last:
            advice += " Preserve earlier gains and fix only the residual mismatch. Avoid repeating a rejected transformation."
        return replace(job, context=context, instruction=job.instruction + advice)


def operand_reversions(old, new):
    """Counterfactuals for co-edited expressions. Revert one subtree per preview."""
    before, after = map(textwrap.dedent, (old, new))
    try:
        trees = [ast.parse(body) for body in (before, after)]
        if any(sum(1 for _ in ast.walk(t)) > 500 for t in trees):
            return
        if not all(t.body and isinstance(t.body[-1], ast.Return) for t in trees):
            return
        a, b = (t.body[-1].value for t in trees)
        if (
            not isinstance(a, ast.BinOp)
            or not isinstance(b, ast.BinOp)
            or type(a.op) != type(b.op)
        ):
            return
        if not all(
            ast.dump(x) != ast.dump(y)
            for x, y in ((a.left, b.left), (a.right, b.right))
        ):
            return
        # Keep the original text everywhere except a changed output operand.
        for x, y in ((a.right, b.right), (a.left, b.left)):
            if not isinstance(x, ast.BinOp) or not isinstance(y, ast.BinOp):
                continue
            prev = ast.get_source_segment(before, x)
            changed = ast.get_source_segment(after, y)
            if (
                not prev
                or not changed
                or "\n" in prev + changed
                or new.count(changed) != 1
            ):
                continue
            variant = new.replace(changed, "(" + prev + ")", 1)
            if variant != old:
                yield variant
    except (ValueError, SyntaxError, RecursionError):
        return


def reversions(old, new):
    """Reduce a failed patch by restoring one changed output or statement group."""
    if len(old.encode()) > 5000 or len(new.encode()) > 5000 or old == new:
        return
    yield from operand_reversions(old, new)
    # Line-aligned statement replacements, with no arbitrary hunk joins.
    try:
        pair = [ast.parse(textwrap.dedent(src)) for src in (old, new)]
        if any(sum(1 for _ in ast.walk(t)) > 500 for t in pair):
            return
        if len(pair[0].body) != len(pair[1].body):
            return
        left, right = old.splitlines(keepends=True), new.splitlines(keepends=True)
        changed = []
        for a, b in zip(pair[0].body, pair[1].body, strict=True):
            if type(a) != type(b) or a.col_offset or b.col_offset:
                return
            if ast.dump(a) != ast.dump(b):
                changed.append((a, b))
        if not 2 <= len(changed) <= 5:
            return
        for a, b in reversed(changed):
            if a.lineno != a.end_lineno or b.lineno != b.end_lineno:
                continue
            if ";" in left[a.lineno - 1] + right[b.lineno - 1]:
                continue
            variant = right.copy()
            variant[b.lineno - 1] = left[a.lineno - 1].rstrip("\n") + (
                "\n" if right[b.lineno - 1].endswith("\n") else ""
            )
            yield "".join(variant)
    except (ValueError, SyntaxError, RecursionError):
        return


def lost_predicates(old, new):
    """Missing calls from branch guards are a reason to withhold trust, not a bug verdict."""

    def calls(text, guards_only):
        tree = ast.parse(textwrap.dedent(text))
        if sum(1 for _ in ast.walk(tree)) > 2500:
            raise ValueError("Body too large")
        nodes = [tree]
        if guards_only:
            nodes = [
                node.test
                for node in ast.walk(tree)
                if isinstance(node, (ast.If, ast.IfExp, ast.While))
            ]
        return {
            ast.dump(node.func)
            for root in nodes
            for node in ast.walk(root)
            if isinstance(node, ast.Call)
            and isinstance(node.func, (ast.Name, ast.Attribute))
        }

    if max(len(old.encode()), len(new.encode())) > 16000:
        return None
    try:
        return len(calls(old, True) - calls(new, False))
    except (SyntaxError, ValueError, RecursionError):
        return None


def owner_packet(search, region, source, check):
    """Distinguish a worker's partial proposal from an accepted edit."""
    from src.coding.swarm_context import excerpt

    data = describe(str(check.get("output", "")), region.path.endswith(".lean"))
    evidence = search.evidence
    if evidence and evidence.region == region and search.current():
        if evidence.last:
            data["attempts"] = evidence.last
        selected = (
            evidence.preferred()
            if evidence.archive and evidence.seeded
            else evidence.best
        )
        if selected and selected not in search.passing:
            # A complete, measured Python parent can be the working draft.
            # Do not let an excerpt or a proposed proof replace an edit anchor.
            if (
                evidence.archive
                and evidence.seeded
                and region.path.endswith(".py")
                and len(selected.encode()) <= 1800
            ):
                data["resume_parent"] = True
            source = selected
            data["partial"] = True
            data["remaining"] = list(evidence.observations.get(source, {}).values())[:2]
        from .case_witness import observed

        if witnesses := observed(evidence, source, "retry"):
            data["untrusted_public_examples"] = witnesses
        if evidence.ledger and (history := evidence.ledger.summary(source)):
            data["check_changes"] = history
    data["failed_proposal"] = excerpt(source, 1800)
    return data
