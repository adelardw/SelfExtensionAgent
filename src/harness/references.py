"""Independent, bounded experiments on public specifications, never on a hidden grader."""

import ast
import json
import math
from dataclasses import dataclass

from .project_probes import BUILTINS, resolve, samples
from .reference_math import definitions, reference


@dataclass(frozen=True)
class Case:
    names: tuple
    args: tuple
    expected: object
    approximate: bool
    digits: int


def peers(laws, labels):
    """Only direct comparisons of two functions on the very same arguments."""
    for (left, relation, right), label in zip(laws, labels, strict=True):
        if (
            relation not in ("==", "~=")
            or left[0] == right[0]
            or not all(
                n.split(".")[-1].isidentifier() and n not in ("var", "const")
                for n in (left[0], right[0])
            )
            or left[1:] != right[1:]
            or left[0] in BUILTINS
            or right[0] in BUILTINS
            or not left[1:]
            or any(x[0] != "var" for x in left[1:])
        ):
            continue
        yield (
            (left[0], right[0]),
            tuple(t[1] for t in left[1:]),
            label.rsplit(" for all ", 1)[1].rstrip("."),
            relation,
        )


def inputs(domain):
    values = samples(domain)
    if domain.endswith("real vectors"):
        # Stress loss of significance, overflow/underflow and scaling. Keep
        # powers of two to avoid unintentional input rounding.
        values = [
            [0.0, 0.0],
            [1.0, -2.0, 3.0],
            [2.0**600, -(2.0**599)],
            [2.0**-600, 2.0**-601],
            [2.0**38, 2.0**38 + 0.25, 2.0**38 - 1.0],
            [2.0**60, 1.0, -(2.0**60)],
            [-1.0, 1.0, -1.0, 1.0],
            [0.125],
            [2.0**-48, 1.0, 2.0**-48],
            *values[:2],
            *values[10:14],
        ]
    elif domain == "real numbers":
        values = [0.0, 1.0, -1.0, 2.0**-42, 2.0**40, 2.0**-360, 2.0**300, *values[3:9]]
    elif domain.endswith("integer lists"):
        values = [
            *values[:10],
            [2, 1, 1, 3],
            [1, 1, 2, 2, 3],
            [-1, 2, 0, -1],
            *values[10:14],
        ]
    return values[:18]


def cases_for(args, domain):
    values = inputs(domain)
    if set(args) == {"x", "y"} and domain.endswith("real vectors"):
        # Independent sampling rarely puts correlated magnitudes in separate
        # operands. Split and reverse a cancellation triple at both boundaries.
        # Also stress differences at a large common offset and aligned products.
        large = 2.0**60
        offset = 2.0**38
        joint = [
            ([large, 1.0], [-large]),
            ([-large], [large, 1.0]),
            ([large, 1.0, -large], [1.0, 1.0, 1.0]),
            ([offset, offset + 0.25], [offset - 0.5, offset]),
            ([large, 1.0], [-large, -1.0]),
        ]
        for x, y in joint:
            yield tuple(x if k == "x" else y for k in args)
        values = values[: -len(joint)]
    for i, x in enumerate(values):
        y = values[(i + 5) % len(values)]
        yield tuple(x if k == "x" else y for k in args)


def plan(task, laws, labels):
    """Derive expected observations before the first candidate is available."""
    groups = []
    skipped = 0
    links = list(peers(laws, labels))
    for offset, spec in enumerate(dict.fromkeys(definitions(task))):
        if offset >= 4:
            break
        if spec.name in BUILTINS or spec.name in (
            "eval",
            "open",
            "exec",
            "compile",
            "input",
            "getattr",
        ):
            continue
        names = [spec.name]
        for pair, args, domain, relation in links:
            # Approximate equality is not transitive. It cannot confer a
            # second contract on the peer without a separate error bound.
            if relation != "==":
                continue
            if spec.name in pair and spec.arguments == args and domain == spec.domain:
                names.extend(n for n in pair if n not in names)
        cases = []
        for args in cases_for(spec.arguments, spec.domain):
            value = reference(spec, dict(zip(spec.arguments, args, strict=True)))
            if value is None:
                skipped += 1
                continue
            expected, digits = value
            cases.append(
                Case(tuple(names[:2]), args, expected, spec.relation == "~=", digits)
            )
        if cases:
            groups.append(cases)
    # Share a finite probe budget across the definitions.
    panel = []
    count = 0
    for i in range(max(map(len, groups), default=0)):
        for group in groups:
            if i < len(group) and count + len(group[i].names) <= 32:
                panel.append(group[i])
                count += len(group[i].names)
    return panel, skipped


def valid(value, depth=0):
    if depth > 4:
        return False
    if isinstance(value, list):
        return len(value) <= 64 and all(valid(v, depth + 1) for v in value)
    if type(value) is str:
        return len(value) <= 200
    if type(value) is int:
        return value.bit_length() <= 1024
    return type(value) is bool or type(value) is float and math.isfinite(value)


def matches(a, b, approx):
    if isinstance(a, list) or isinstance(b, list):
        return (
            isinstance(a, list)
            and isinstance(b, list)
            and len(a) == len(b)
            and all(matches(x, y, approx) for x, y in zip(a, b))
        )
    if type(a) is bool or type(b) is bool:
        return a is b
    if approx and type(a) in (int, float) and type(b) in (int, float):
        try:
            return math.isclose(a, b, abs_tol=1e-9, rel_tol=1e-7)
        except OverflowError:
            return a == b
    return a == b


async def observe(sources, requests, prepare):
    from .project_probes import run_isolated

    if not requests or len(requests) > 32:
        return None
    modules = resolve(sources, {n for n, _ in requests})
    if not modules:
        return None
    payload = [(modules[n], n.split(".")[-1], args) for n, args in requests]
    result = await run_isolated(sources, payload, prepare, reference_mode=True)
    if not result or len(result) > 23500:
        return None
    try:
        parsed = json.loads(result)
    except (ValueError, RecursionError):
        return None
    if not isinstance(parsed, list) or len(parsed) != len(requests):
        return None
    for row in parsed:
        if not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int:
            return None
        status, value = row
        if status == 0:
            if not valid(value):
                return None
        elif status not in (1, 2) or value is not None:
            return None
    return parsed


def compare(cases, rows):
    """A shared failure requires two matching wrong observations on the same input."""
    failures = []
    unknown = shared = index = 0
    for case in cases:
        results = rows[index : index + len(case.names)]
        index += len(case.names)
        wrong = [
            name
            for name, (status, y) in zip(case.names, results, strict=True)
            if status == 1
            or (status == 0 and not matches(y, case.expected, case.approximate))
        ]
        unknown += sum(v[0] == 2 for v in results)
        if not wrong:
            continue
        common = (
            len(wrong) == 2
            and results[0][0] == results[1][0] == 0
            and matches(results[0][1], results[1][1], case.approximate)
        )
        shared += int(common)
        example = json.dumps(case.args, allow_nan=False, separators=(",", ":"))
        failures.append(
            (not common, len(example), example, tuple(wrong), case.expected)
        )
    return failures, shared, unknown


def describe(failures, *, trusted):
    single, _, example, names, want = min(failures, key=lambda f: f[:3])
    kind = "Mismatch" if single else "Shared mismatch"
    scope = "definition" if trusted else "unconfirmed independent reference"
    message = f"{kind} against {scope}: {', '.join(names)} at args={example}."
    if trusted:
        message += " Expected " + json.dumps(want, allow_nan=False) + "."
    else:
        message += " Re-derive from the specification. Do not copy the other answer."
    return message[:700]


def controls(text, names):
    """Only literal public assertions. Do not use any candidate output as a label."""
    for line in text.splitlines():
        if not line.strip().startswith("assert ") or len(line) > 400:
            continue
        try:
            test = ast.parse(line.strip()).body[0].test
            if not isinstance(test, ast.Compare) or not all(
                isinstance(op, ast.Eq) for op in test.ops
            ):
                continue
            seq = [test.left, *test.comparators]
            expected = ast.literal_eval(seq[-1])
            for call in seq[:-1]:
                if (
                    not isinstance(call, ast.Call)
                    or call.keywords
                    or ast.unparse(call.func) not in names
                ):
                    continue
                args = tuple(ast.literal_eval(a) for a in call.args)
                if valid(expected) and all(valid(v) for v in args):
                    yield args, expected
        except (ValueError, SyntaxError, RecursionError, TypeError, OverflowError):
            continue


def fingerprint(text, name):
    """Filter trivial aliases of an implementation, including renamed copies."""
    node = next(
        (
            x
            for x in ast.parse(text).body
            if isinstance(x, ast.FunctionDef) and x.name == name
        ),
        None,
    )
    if node is None:
        return None
    if ast.get_docstring(node) is not None:
        node.body = node.body[1:]
    names = {}
    for token in ast.walk(node):
        if isinstance(token, ast.Name):
            token.id = names.setdefault(token.id, str(len(names)))
        elif isinstance(token, ast.arg):
            token.arg = names.setdefault(token.arg, str(len(names)))
    return ast.dump(ast.Module(body=node.body, type_ignores=[]))


class References:
    def __init__(self, task, laws, labels):
        self.panel, self.skipped = plan(task, laws, labels)
        self.joint = False
        self.planned = False
        self.attempted = False
        self.blind = []
        self.failures_by_actor = {}
        self.disputed = False
        self.confirmed = set()
        self.pending = None
        if not self.panel and not self.skipped:
            for names, args, domain, relation in peers(laws, labels):
                if domain.startswith("domain ") or any("." in n for n in names):
                    continue
                anchors = [
                    (a, b) for a, b in controls(task, names) if len(a) == len(args)
                ][:4]
                if anchors:
                    self.pending = (names, args, domain, relation, anchors)
                    break

    async def build(self, search, sources, *, method=None):
        from .action_policy import Option, Room, rank
        from .crosscheck import Panel, propose, room

        if self.attempted or not self.pending or not room(search, 1):
            return
        names, args, domain, relation, anchors = self.pending
        if method is None and (
            rank(
                search.record,
                "independent-reference",
                Room.read(search.o),
                {"retain": Option(0.3), "enumerate": Option(0.78, 5000, 1, 15)},
            )
            != "enumerate"
        ):
            return
        self.attempted = True
        name = names[0]
        spec = Panel(name, False, tuple(anchors), ())
        trials = list(cases_for(args, domain))[:14]
        if method == "team":
            from .joint import design

            extra = await design(
                search, spec, domain, args, trials + [a for a, _ in anchors]
            )
            trials.extend(extra)
            from .joint import choose

            if (
                not room(search, 3)
                or choose(search, sources, domain, trusted=False, designed=True)
                != "reference"
            ):
                search.record("joint-abstain", reason="reserve-after-design")
                return
        reply = await propose(search, spec, "main", method="project", diagnosis=domain)
        if not reply:
            return
        actor, source = reply
        modules = resolve(sources, names)
        key = fingerprint(source, name)
        if (
            not key
            or not modules
            or any(
                key == fingerprint(sources[modules[n].replace(".", "/") + ".py"], n)
                for n in names
            )
        ):
            search.record("reference-reject", actor=actor, reason="same-structure")
            return
        trials = [a for a, _ in anchors] + trials
        rows = await observe(
            {"independent.py": source}, [(name, a) for a in trials], None
        )
        if (
            not rows
            or any(code for code, _ in rows)
            or any(
                not matches(row[1], b, relation == "~=")
                for row, (_, b) in zip(rows, anchors)
            )
        ):
            search.record(
                "reference-reject", actor=actor, reason="control-or-stability"
            )
            return
        self.blind = [
            Case(names, a, r[1], relation == "~=", 0)
            for a, r in zip(trials[len(anchors) :], rows[len(anchors) :], strict=True)
        ]
        search.record(
            "reference-built", actor=actor, controls=len(anchors), cases=len(self.blind)
        )

    async def corroborate(self, search, failures):
        """A separate blind prediction may justify exploring a repair. Never veto delivery."""
        from .crosscheck import Panel, propose, room

        if not room(search, 1):
            return
        names, _, domain, relation, anchors = self.pending
        candidates = sorted(failures, key=lambda f: f[:3])
        examples = {f[2]: f[4] for f in candidates[:3]}
        reply = await propose(
            search,
            Panel(names[0], False, tuple(anchors), ()),
            "main",
            list(map(json.loads, examples)),
            predict=True,
            method="project-predict",
            diagnosis=domain,
        )
        if reply:
            actor, observations = reply
            self.confirmed = {
                k
                for (k, expected), obs in zip(
                    examples.items(), observations, strict=True
                )
                if matches(obs, expected, relation == "~=")
            }
            search.record(
                "reference-corroboration",
                actor=actor,
                probes=len(examples),
                supported=len(self.confirmed),
            )

    async def check(self, search, sources, actor, prepare):
        if self.joint and actor == "live" and self.pending and not self.blind:
            self.disputed = True
        if not self.joint or actor == "live" or self.planned:
            return await self._check(search, sources, actor, prepare)
        from .joint import choose, extremes, receipt, snapshot

        self.planned = True
        start = snapshot(search)
        method = "retain"
        if self.panel:
            if any(c.approximate for c in self.panel) and "real numbers" in search.task:
                method = choose(search, sources, "real numbers", trusted=True)
                if method == "extremes":
                    extra = extremes(search.task, self.panel)
                    self.panel.extend(extra)
                    search.record("joint-design", actor="local", accepted=len(extra))
        elif self.pending:
            method = choose(search, sources, self.pending[2], trusted=False)
            if method == "retain":
                self.attempted = True
        result = await self._check(search, sources, actor, prepare, method=method)
        if self.pending and not self.blind:
            # Unavailable evidence cannot earn a positive memory update or
            # trigger an unpriced retry on a subsequent candidate.
            self.attempted = True
            self.disputed = True
        receipt(
            search,
            start,
            method,
            cases=len(self.panel or self.blind),
            disputed=bool(result),
            supported=bool(self.confirmed),
            evidence="definition"
            if self.panel
            else "model"
            if self.blind
            else "unavailable",
        )
        return result

    async def _check(self, search, sources, actor, prepare, *, method=None):
        # A first draft may fail public tests. Allow the first working child
        # to trigger the same isolated request, still owned by the root.
        initial = actor != "live" and self.pending and not self.attempted
        if initial:
            await self.build(search, sources, method=method)
        cases = self.panel or self.blind
        if not cases:
            if self.skipped:
                search.record(
                    "reference-abstain",
                    actor=actor,
                    reason="no-stable-reference",
                    skipped=self.skipped,
                )
                if actor == "live":
                    self.disputed = True
            return ""
        requests = [(n, c.args) for c in cases for n in c.names]
        rows = await observe(sources, requests, prepare)
        failures, shared, unknown = (
            compare(cases, rows) if rows else ([], 0, len(requests))
        )
        trusted = bool(self.panel)
        search.record(
            "reference-check",
            actor=actor,
            method="definition" if trusted else "independent",
            cases=len(cases),
            skipped=self.skipped,
            precision=max(c.digits for c in cases),
            escalated=sum(c.digits > 56 for c in cases),
            failed=len(failures),
            shared=shared,
            unknown=unknown,
        )
        if not trusted and actor == "live":
            self.disputed = bool(failures or unknown)
        if failures and not trusted and initial:
            if self.joint:
                from .joint import choose

                if (
                    choose(
                        search, sources, self.pending[2], trusted=False, confirm=True
                    )
                    == "confirm"
                ):
                    await self.corroborate(search, failures)
            else:
                await self.corroborate(search, failures)
        if not trusted:
            failures = [f for f in failures if f[2] in self.confirmed]
        if failures and actor != "live":
            names = frozenset(n for f in failures for n in f[3])
            self.failures_by_actor[actor] = (
                names if trusted else frozenset(),
                bool(shared),
            )
        if failures and (trusted or actor != "live"):
            return describe(failures, trusted=trusted)
        if trusted and unknown:
            return "Cannot confirm independent definition. Check the function signature and output type."
        return ""
